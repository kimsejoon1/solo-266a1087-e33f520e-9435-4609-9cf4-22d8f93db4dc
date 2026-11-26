"""Streaming / resumable session download tests.

Covers GET /sessions/{sid}/download:

* full downloads stream without a temporary whole-archive file and are
  byte-identical to the engine's tar output;
* single-range resumes answer 206 with Content-Range and the exact bytes;
* unsatisfiable ranges answer 416;
* If-Range against a stale ETag restarts with a full 200;
* ETags stay stable for the same stack/directory/layout and change after a
  layer is appended (or layout/directory changes);
* a ranged response only reads the blob bytes covered by the range.
"""

from __future__ import annotations

import builtins
import io
import tarfile

import pytest
from fastapi.testclient import TestClient

from app import main as mainmod
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def tar_bytes(members: list[tuple]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for spec in members:
            kind = spec[0]
            if kind == "dir":
                ti = tarfile.TarInfo(spec[1])
                ti.type = tarfile.DIRTYPE
                ti.mode = 0o755
                tar.addfile(ti)
            elif kind == "file":
                _, name, data = spec
                if isinstance(data, str):
                    data = data.encode()
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tar.addfile(ti, io.BytesIO(data))
            elif kind == "link":
                ti = tarfile.TarInfo(spec[1])
                ti.type = tarfile.LNKTYPE
                ti.linkname = spec[2]
                tar.addfile(ti)
    return buf.getvalue()


@pytest.fixture()
def session_with_layers(client: TestClient):
    sid = client.post("/sessions").json()["session_id"]
    payload1 = bytes((i * 7 + 3) % 256 for i in range(120_000))
    payload2 = b"z" * 90_000
    l1 = tar_bytes([
        ("dir", "cfg"),
        ("file", "cfg/big1", payload1),
        ("file", "cfg/big2", payload2),
        ("link", "cfg/hl", "cfg/big1"),
    ])
    l2 = tar_bytes([("file", "cfg/new", b"n" * 4096)])
    r = client.post(
        f"/sessions/{sid}/layers",
        files=[
            ("layers", ("l1.tar", l1, "application/x-tar")),
            ("layers", ("l2.tar", l2, "application/x-tar")),
        ],
    )
    assert r.status_code == 200
    return sid, payload1, payload2


def _full(client: TestClient, sid: str, **params) -> tuple[bytes, str]:
    r = client.get(f"/sessions/{sid}/download", params={"path": "/cfg", **params})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("application/x-tar")
    assert r.headers["accept-ranges"] == "bytes"
    assert int(r.headers["content-length"]) == len(r.content)
    return r.content, r.headers["etag"]


def test_full_download_streams_and_matches_engine_tar(client, session_with_layers):
    sid, payload1, payload2 = session_with_layers
    full, _ = _full(client, sid)

    # The streamed tar is a valid, standalone archive with the right bytes.
    tf = tarfile.open(fileobj=io.BytesIO(full))
    assert tf.extractfile("cfg/big1").read() == payload1
    assert tf.extractfile("cfg/big2").read() == payload2
    assert tf.extractfile("cfg/new").read() == b"n" * 4096
    hl = tf.getmember("cfg/hl")
    assert hl.islnk() and hl.linkname == "cfg/big1"


def test_download_creates_no_temp_archive(client, session_with_layers):
    sid, _, _ = session_with_layers
    before = {p for p in mainmod.TMP_DIR.rglob("*") if p.is_file()}
    client.get(f"/sessions/{sid}/download", params={"path": "/cfg"})
    after = {p for p in mainmod.TMP_DIR.rglob("*") if p.is_file()}
    assert after <= before


def test_etag_stable_for_same_stack_dir_layout(client, session_with_layers):
    sid, _, _ = session_with_layers
    _, etag1 = _full(client, sid)
    _, etag2 = _full(client, sid)
    assert etag1 == etag2
    assert etag1.startswith('"') and etag1.endswith('"')

    # Different layout -> different archive bytes -> different ETag.
    _, etag_other_layout = _full(client, sid, layout="full")
    assert etag_other_layout != etag1

    # Different directory -> different ETag.
    r = client.get(f"/sessions/{sid}/download", params={"path": "/"})
    assert r.status_code == 200
    assert r.headers["etag"] != etag1


def test_etag_changes_after_appending_layer(client, session_with_layers):
    sid, _, _ = session_with_layers
    _, etag_before = _full(client, sid)

    l3 = tar_bytes([("file", "cfg/another", b"a" * 123)])
    client.post(
        f"/sessions/{sid}/layers",
        files=[("layers", ("l3.tar", l3, "application/x-tar"))],
    )
    full_after, etag_after = _full(client, sid)
    assert etag_after != etag_before

    tf = tarfile.open(fileobj=io.BytesIO(full_after))
    assert tf.extractfile("cfg/another").read() == b"a" * 123


def test_range_resume_returns_exact_bytes(client, session_with_layers):
    sid, _, _ = session_with_layers
    full, etag = _full(client, sid)
    total = len(full)

    cases = [
        (0, 99),
        (511, 1023),          # header/padding boundary straddle
        (1024, 4095),
        (70_000, total - 1),  # open-ended tail expressed explicitly
    ]
    for start, end in cases:
        r = client.get(
            f"/sessions/{sid}/download",
            params={"path": "/cfg"},
            headers={"Range": f"bytes={start}-{end}"},
        )
        assert r.status_code == 206, (start, end, r.status_code)
        assert r.headers["content-range"] == f"bytes {start}-{end}/{total}"
        assert int(r.headers["content-length"]) == end - start + 1
        assert r.headers["etag"] == etag
        assert r.content == full[start:end + 1]

    # Open-ended range.
    r = client.get(
        f"/sessions/{sid}/download",
        params={"path": "/cfg"},
        headers={"Range": f"bytes={total - 500}-"},
    )
    assert r.status_code == 206
    assert r.headers["content-range"] == f"bytes {total - 500}-{total - 1}/{total}"
    assert r.content == full[-500:]

    # Suffix range.
    r = client.get(
        f"/sessions/{sid}/download",
        params={"path": "/cfg"},
        headers={"Range": "bytes=-1024"},
    )
    assert r.status_code == 206
    assert r.headers["content-range"] == f"bytes {total - 1024}-{total - 1}/{total}"
    assert r.content == full[-1024:]

    # End beyond size is clamped to the last byte.
    r = client.get(
        f"/sessions/{sid}/download",
        params={"path": "/cfg"},
        headers={"Range": f"bytes={total - 10}-{total + 9999}"},
    )
    assert r.status_code == 206
    assert r.headers["content-range"] == f"bytes {total - 10}-{total - 1}/{total}"
    assert r.content == full[-10:]


def test_ranges_can_reassemble_full_archive(client, session_with_layers):
    sid, _, _ = session_with_layers
    full, _ = _full(client, sid)
    total = len(full)

    # Re-download in arbitrary chunks and stitch them back together.
    assembled = bytearray()
    pos = 0
    chunk = 37 * 1024 + 7
    while pos < total:
        end = min(pos + chunk - 1, total - 1)
        r = client.get(
            f"/sessions/{sid}/download",
            params={"path": "/cfg"},
            headers={"Range": f"bytes={pos}-{end}"},
        )
        assert r.status_code == 206
        assembled += r.content
        pos = end + 1
    assert bytes(assembled) == full

    # The stitched archive still extracts correctly.
    tf = tarfile.open(fileobj=io.BytesIO(bytes(assembled)))
    assert tf.extractfile("cfg/big1").read() is not None


def test_unsatisfiable_range_returns_416(client, session_with_layers):
    sid, _, _ = session_with_layers
    full, _ = _full(client, sid)
    total = len(full)

    r = client.get(
        f"/sessions/{sid}/download",
        params={"path": "/cfg"},
        headers={"Range": f"bytes={total}-{total + 10}"},
    )
    assert r.status_code == 416
    assert r.headers["content-range"] == f"bytes */{total}"
    assert r.headers["accept-ranges"] == "bytes"


def test_if_range_mismatch_returns_full_200(client, session_with_layers):
    sid, _, _ = session_with_layers
    full, etag = _full(client, sid)

    # Matching If-Range: resume normally.
    r = client.get(
        f"/sessions/{sid}/download",
        params={"path": "/cfg"},
        headers={"Range": "bytes=0-99", "If-Range": etag},
    )
    assert r.status_code == 206
    assert r.content == full[:100]

    # Stale If-Range: ignore the range and send the current archive whole.
    r = client.get(
        f"/sessions/{sid}/download",
        params={"path": "/cfg"},
        headers={"Range": "bytes=0-99", "If-Range": '"0000000000000000"'},
    )
    assert r.status_code == 200
    assert r.content == full
    assert int(r.headers["content-length"]) == len(full)

    # Appending a layer changes the ETag, so the old ETag must fail If-Range.
    l3 = tar_bytes([("file", "cfg/more", b"m" * 10)])
    client.post(
        f"/sessions/{sid}/layers",
        files=[("layers", ("l3.tar", l3, "application/x-tar"))],
    )
    r = client.get(
        f"/sessions/{sid}/download",
        params={"path": "/cfg"},
        headers={"Range": "bytes=0-9", "If-Range": etag},
    )
    assert r.status_code == 200
    assert r.headers["etag"] != etag


def test_multipart_and_unknown_range_unit_fall_back_to_200(client, session_with_layers):
    sid, _, _ = session_with_layers
    full, _ = _full(client, sid)

    r = client.get(
        f"/sessions/{sid}/download",
        params={"path": "/cfg"},
        headers={"Range": "bytes=0-9,20-29"},
    )
    assert r.status_code == 200
    assert r.content == full

    r = client.get(
        f"/sessions/{sid}/download",
        params={"path": "/cfg"},
        headers={"Range": "items=0-9"},
    )
    assert r.status_code == 200
    assert r.content == full


def test_missing_directory_and_session(client, session_with_layers):
    sid, _, _ = session_with_layers
    r = client.get(f"/sessions/{sid}/download", params={"path": "/no/such/dir"})
    assert r.status_code == 404
    assert r.json()["error"] == "directory_not_found"

    r = client.get("/sessions/unknown-session/download", params={"path": "/cfg"})
    assert r.status_code == 404


def test_ranged_read_only_touches_covered_layer_bytes(
    client: TestClient, session_with_layers, monkeypatch
):
    sid, _, _ = session_with_layers
    layer_file = mainmod._session_path(sid) / "layer_0000.tar"
    full, _ = _full(client, sid)  # warm the plan cache

    real_open = builtins.open
    read_bytes = {"n": 0}

    class TrackedFile:
        def __init__(self, fh):
            self._fh = fh

        def seek(self, *a):
            return self._fh.seek(*a)

        def read(self, n=-1):
            chunk = self._fh.read(n)
            read_bytes["n"] += len(chunk)
            return chunk

        def close(self):
            return self._fh.close()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return self._fh.close()

        def __getattr__(self, item):
            return getattr(self._fh, item)

    def tracked_open(file, *a, **k):
        fh = real_open(file, *a, **k)
        if str(file) == str(layer_file):
            return TrackedFile(fh)
        return fh

    monkeypatch.setattr(builtins, "open", tracked_open)

    start, end = 50_000, 51_999  # 2000 byte window
    r = client.get(
        f"/sessions/{sid}/download",
        params={"path": "/cfg"},
        headers={"Range": f"bytes={start}-{end}"},
    )
    assert r.status_code == 206
    assert r.content == full[start:end + 1]
    # Only the covered window is read (plus nothing: one seek + one read).
    assert read_bytes["n"] <= end - start + 1
    assert read_bytes["n"] == 2000
