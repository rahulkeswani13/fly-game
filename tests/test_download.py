"""Stage 2 tests: raw download/verification tooling (fast, local, no real network).

Uses ``file://`` URLs and a local Range-capable HTTP server so the registry,
checksum writing, idempotency, mismatch handling, and resume path are all
exercised without touching GCS.
"""

import hashlib
import http.server
import threading

import pytest

from flypong.connectome import download as dl
from flypong.connectome.download import RawFileSpec, ensure_raw


def make_registry(src_dir, contents):
    """Write source files and return a registry of specs with file:// URLs."""
    src_dir.mkdir(parents=True, exist_ok=True)
    specs = []
    for i, content in enumerate(contents):
        path = src_dir / f"file{i}.bin"
        path.write_bytes(content)
        specs.append(
            RawFileSpec(
                name=f"file{i}.bin",
                url=f"file://{path}",
                expected_bytes=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
            )
        )
    return tuple(specs)


def test_ensure_raw_downloads_and_writes_checksums(tmp_path):
    specs = make_registry(tmp_path / "src", [b"alpha", b"beta-gamma"])
    raw = tmp_path / "raw"

    measured = ensure_raw(raw, files=specs)
    assert measured == {s.name: s.sha256 for s in specs}
    for spec in specs:
        assert (raw / spec.name).read_bytes() == (
            (tmp_path / "src" / spec.name).read_bytes()
        )

    checksums = raw / "checksums.txt"
    assert checksums.is_file()
    lines = checksums.read_text().strip().split("\n")
    assert lines == sorted(lines)  # sorted by filename
    assert lines[0] == f"{specs[0].sha256}  file0.bin"
    # sha256sum -c compatible.
    assert all(len(line.split("  ")) == 2 for line in lines)


def test_ensure_raw_is_idempotent(tmp_path, monkeypatch):
    specs = make_registry(tmp_path / "src", [b"one", b"two"])
    raw = tmp_path / "raw"
    ensure_raw(raw, files=specs)

    def _fail(*args, **kwargs):  # no download may happen on the second run
        raise AssertionError("download_file called although files verified")

    monkeypatch.setattr(dl, "download_file", _fail)
    measured = ensure_raw(raw, files=specs)
    assert measured == {s.name: s.sha256 for s in specs}


def test_ensure_raw_mismatch_raises_and_force_repairs(tmp_path):
    specs = make_registry(tmp_path / "src", [b"payload"])
    raw = tmp_path / "raw"
    ensure_raw(raw, files=specs)

    # Corrupt the verified file (same size, wrong content -> hash mismatch).
    (raw / "file0.bin").write_bytes(b"pAyLoAd")
    with pytest.raises(RuntimeError) as excinfo:
        ensure_raw(raw, files=specs)
    assert "sha256" in str(excinfo.value)
    assert "--force" in str(excinfo.value)

    measured = ensure_raw(raw, files=specs, force=True)
    assert measured["file0.bin"] == specs[0].sha256
    assert (raw / "file0.bin").read_bytes() == b"payload"


def test_ensure_raw_size_mismatch_also_raises(tmp_path):
    specs = make_registry(tmp_path / "src", [b"payload"])
    raw = tmp_path / "raw"
    ensure_raw(raw, files=specs)
    (raw / "file0.bin").write_bytes(b"payload CORRUPT")  # different size
    with pytest.raises(RuntimeError, match="does not match the registry"):
        ensure_raw(raw, files=specs)


def test_ensure_raw_download_disabled_missing_raises(tmp_path):
    specs = make_registry(tmp_path / "src", [b"data"])
    raw = tmp_path / "raw"  # empty target
    with pytest.raises(RuntimeError, match="missing"):
        ensure_raw(raw, files=specs, download=False)


def test_ensure_raw_skips_correct_extra_files(tmp_path):
    """Files in raw_dir that are not in the registry are left alone."""
    specs = make_registry(tmp_path / "src", [b"abc"])
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "unrelated.txt").write_text("keep me")
    ensure_raw(raw, files=specs)
    assert (raw / "unrelated.txt").read_text() == "keep me"


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves one in-class byte string with Range support."""

    data = b""
    range_seen = []

    def do_GET(self):  # noqa: N802 (http.server API)
        data = type(self).data
        rng = self.headers.get("Range")
        type(self).range_seen.append(rng)
        start = 0
        if rng and rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0])
            body = data[start:]
            self.send_response(206)
            self.send_header(
                "Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}"
            )
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence test output
        pass


@pytest.fixture()
def range_server():
    handler = type("Handler", (_RangeHandler,), {"data": b"", "range_seen": []})
    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield handler, f"http://127.0.0.1:{server.server_address[1]}/data.bin"
    server.shutdown()
    server.server_close()


def test_download_resumes_from_partial_file(tmp_path, range_server):
    handler, url = range_server
    payload = bytes(range(256)) * 64  # 16 KiB, compressible-none content
    handler.data = payload

    spec = RawFileSpec(
        name="resumed.bin",
        url=url,
        expected_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    dest = tmp_path / "resumed.bin"
    part = dest.with_name("resumed.bin.part")
    half = len(payload) // 2
    part.write_bytes(payload[:half])  # simulate an interrupted download

    dl.download_file(spec, dest)

    assert handler.range_seen[-1] == f"bytes={half}-"  # Range was honored
    assert dest.read_bytes() == payload
    assert not part.exists()  # atomic rename after verification


def test_download_rejects_wrong_content(tmp_path, range_server):
    handler, url = range_server
    payload = b"this is NOT what the registry expects"
    handler.data = payload
    spec = RawFileSpec(
        name="bad.bin",
        url=url,
        expected_bytes=len(payload),
        sha256=hashlib.sha256(b"different content").hexdigest(),
    )
    with pytest.raises(RuntimeError, match="does not match registry"):
        dl.download_file(spec, tmp_path / "bad.bin")
    # The unverified file must not appear under its final name.
    assert not (tmp_path / "bad.bin").exists()


def test_registry_pins_the_three_official_files():
    """The real registry matches docs/data_sources.md (URLs, sizes, hashes)."""
    names = {spec.name for spec in dl.RAW_FILES}
    assert names == {
        "body-annotations-male-cns-v1.0-minconf-0.5.feather",
        "body-neurotransmitters-male-cns-v1.0.feather",
        "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
    }
    for spec in dl.RAW_FILES:
        assert spec.url.startswith(dl.GCS_BASE_URL)
        assert spec.expected_bytes > 0
        assert len(spec.sha256) == 64
    weights = next(
        s for s in dl.RAW_FILES if "connectome-weights" in s.name
    )
    assert weights.expected_bytes == 1_051_241_946
    assert weights.sha256 == (
        "e35da783d1c686b2b58b3b87cd6a403ae43bfcfba8bff28e08ef752c1a56afc1"
    )
