"""Download and verify MaleCNS v1.0 bulk data files (Stage 2; PLAN §4).

Registry-driven, idempotent raw-data fetcher. For each registered file:

1. if the file exists and its sha256 matches the registry -> skip;
2. if it exists but the sha256 mismatches -> raise (or redownload with
   ``force=True``);
3. if it is missing -> download with resume support (HTTP ``Range``), verify
   size + sha256, then atomically move it into place.

After a successful run ``<raw_dir>/checksums.txt`` is written in
``sha256sum -c`` compatible form (``<hash>  <filename>``, sorted by filename),
so the file can be re-verified with ``shasum -a 256 -c checksums.txt``.

Source of truth for URLs / sizes / hashes: ``docs/data_sources.md`` (verified
2026-09-12 against the official MaleCNS download page, live GCS HEAD requests,
and the independently pinned hashes in the WING and flm reference repos).

No neuPrint fallback here: PLAN §4 prefers the static bulk files.

Usage::

    python -m flypong.connectome.download [--raw-dir DIR] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from flypong.logging_util import get_logger

__all__ = [
    "GCS_BASE_URL",
    "RAW_FILES",
    "RawFileSpec",
    "checksums_path",
    "download_file",
    "ensure_raw",
    "file_sha256",
    "main",
    "verify_raw_file",
    "write_checksums",
]

log = get_logger(__name__)

#: Official public GCS bucket for MaleCNS v1.0 flat connectome files
#: (verified: plain GET, no auth; see docs/data_sources.md).
GCS_BASE_URL = (
    "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome"
)


@dataclass(frozen=True)
class RawFileSpec:
    """One raw MaleCNS bulk file: official URL, size, and pinned sha256."""

    name: str
    url: str
    expected_bytes: int
    sha256: str


def _spec(name: str, expected_bytes: int, sha256: str) -> RawFileSpec:
    return RawFileSpec(
        name=name,
        url=f"{GCS_BASE_URL}/{name}",
        expected_bytes=expected_bytes,
        sha256=sha256,
    )


#: The three files MaleCNS v1.0 preprocessing needs (PLAN §4; hashes pinned by
#: the WING and flm reference repos and verified locally on 2026-09-12).
RAW_FILES: tuple[RawFileSpec, ...] = (
    _spec(
        "body-annotations-male-cns-v1.0-minconf-0.5.feather",
        14_483_314,
        "2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2",
    ),
    _spec(
        "body-neurotransmitters-male-cns-v1.0.feather",
        43_282_834,
        "95c9289220663abeb3409f3ad9e5a7f8a53f8093f5139d15502cd08da8879621",
    ),
    _spec(
        "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
        1_051_241_946,
        "e35da783d1c686b2b58b3b87cd6a403ae43bfcfba8bff28e08ef752c1a56afc1",
    ),
)

#: Name of the checksum manifest written into the raw directory.
CHECKSUMS_FILENAME = "checksums.txt"

_DOWNLOAD_CHUNK = 1 << 20  # 1 MiB


def file_sha256(path: str | os.PathLike[str], chunk_size: int = _DOWNLOAD_CHUNK) -> str:
    """Stream-hash a file with sha256 without loading it into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_file(path: str | os.PathLike[str], spec: RawFileSpec) -> tuple[bool, str]:
    """Verify an existing file against its registry spec.

    Returns ``(ok, detail)`` where ``detail`` is the sha256 hex digest on
    success or a human-readable reason on failure. Size is checked first
    (cheap); a full streamed sha256 hash decides the rest.
    """
    path = Path(path)
    if not path.is_file():
        return False, "file is missing"
    size = path.stat().st_size
    if size != spec.expected_bytes:
        return False, f"size {size} != expected {spec.expected_bytes}"
    actual = file_sha256(path)
    if actual != spec.sha256:
        return False, f"sha256 {actual} != expected {spec.sha256}"
    return True, actual


def download_file(
    spec: RawFileSpec,
    dest: str | os.PathLike[str],
    chunk_size: int = _DOWNLOAD_CHUNK,
) -> None:
    """Download ``spec.url`` to ``dest`` with HTTP ``Range`` resume support.

    The file is downloaded to ``<dest>.part`` and atomically renamed to
    ``dest`` only after the size and sha256 match the registry spec, so a
    complete ``dest`` is always a verified file. If ``<dest>.part`` exists
    (interrupted download) the server is asked to resume from its size; if
    the server cannot honor Range (or the URL is not HTTP, e.g. ``file://``)
    the download restarts from zero. Raises :class:`RuntimeError` when the
    final content does not match the spec.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    start = part.stat().st_size if part.is_file() else 0
    if start == spec.expected_bytes:
        # A previous run finished the bytes but died before the rename.
        os.replace(part, dest)
        return

    request = urllib.request.Request(spec.url)
    resume_attempted = False
    if start > 0:
        request.add_header("Range", f"bytes={start}-")
        resume_attempted = True
        log.info(
            "downloading %s -> %s (resuming from %d bytes)",
            spec.url, dest, start,
        )
    else:
        log.info("downloading %s -> %s", spec.url, dest)

    digest = hashlib.sha256()
    mode = "ab"
    if resume_attempted:
        # Seed the digest with the prefix we are about to keep so the final
        # verification covers the whole file, not just the resumed tail.
        with open(part, "rb") as existing:
            while True:
                chunk = existing.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)

    try:
        with urllib.request.urlopen(request) as resp:  # noqa: S310 (registry URLs)
            status = getattr(resp, "status", None)
            if status == 206 and resume_attempted:
                mode = "ab"  # server honored Range: append the tail
            else:
                # No Range support (or fresh start): rewrite from scratch.
                mode = "wb"
                digest = hashlib.sha256()
            received = 0
            with open(part, mode) as out:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
    except Exception as exc:  # pragma: no cover - network error path
        raise RuntimeError(f"download failed for {spec.url}: {exc}") from exc

    size = part.stat().st_size
    actual_sha = digest.hexdigest()
    if size != spec.expected_bytes or actual_sha != spec.sha256:
        raise RuntimeError(
            f"downloaded file does not match registry for {spec.name}: "
            f"size {size} (expected {spec.expected_bytes}), "
            f"sha256 {actual_sha} (expected {spec.sha256})"
        )
    os.replace(part, dest)
    log.info("verified %s (%d bytes, sha256 ok)", dest.name, size)


def checksums_path(raw_dir: str | os.PathLike[str]) -> Path:
    """Path of the checksum manifest inside ``raw_dir``."""
    return Path(raw_dir) / CHECKSUMS_FILENAME


def write_checksums(
    raw_dir: str | os.PathLike[str], hashes: dict[str, str]
) -> Path:
    """Write ``checksums.txt`` (``<sha256>  <name>`` per line, sorted)."""
    path = checksums_path(raw_dir)
    lines = [f"{hashes[name]}  {name}" for name in sorted(hashes)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def ensure_raw(
    raw_dir: str | os.PathLike[str],
    force: bool = False,
    files: tuple[RawFileSpec, ...] = RAW_FILES,
    download: bool = True,
) -> dict[str, str]:
    """Make sure every registered raw file exists in ``raw_dir``, verified.

    Idempotent: complete, hash-verified files are skipped without network
    access. Missing files are downloaded (unless ``download=False``); files
    whose sha256 mismatches raise :class:`RuntimeError` unless ``force=True``
    triggers a redownload. Writes ``checksums.txt`` on success and returns
    ``{filename: sha256}`` for all registered files.
    """
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)

    measured: dict[str, str] = {}
    for spec in files:
        path = raw / spec.name
        if path.is_file():
            ok, detail = verify_raw_file(path, spec)
            if ok:
                log.info("ok: %s (sha256 verified)", spec.name)
                measured[spec.name] = detail
                continue
            if not force:
                raise RuntimeError(
                    f"raw file {path} exists but does not match the registry "
                    f"({detail}). Re-delete it or re-run with --force to "
                    f"redownload."
                )
            log.warning("redownloading %s (%s)", spec.name, detail)
            path.unlink()
        elif not download:
            raise RuntimeError(
                f"raw file {path} is missing and downloading is disabled "
                f"(--skip-download); run "
                f"`python -m flypong.connectome.download --raw-dir {raw}` first."
            )
        if spec.name not in measured:
            download_file(spec, path)
            ok, detail = verify_raw_file(path, spec)
            if not ok:  # pragma: no cover - defensive; download_file verifies
                raise RuntimeError(f"post-download verification failed: {detail}")
            measured[spec.name] = detail

    write_checksums(raw, measured)
    return measured


def main(argv: list[str] | None = None) -> int:
    """CLI entry: ``python -m flypong.connectome.download``."""
    parser = argparse.ArgumentParser(
        prog="download",
        description=(
            "Download and sha256-verify the MaleCNS v1.0 raw data files "
            "into data/raw/ and write checksums.txt (Stage 2, PLAN §4)."
        ),
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Target directory for raw files (default: data/raw).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload files whose sha256 does not match the registry.",
    )
    args = parser.parse_args(argv)
    try:
        hashes = ensure_raw(args.raw_dir, force=args.force)
    except RuntimeError as exc:
        print(f"download: FAILED — {exc}", file=sys.stderr)
        return 1
    for name in sorted(hashes):
        print(f"{hashes[name]}  {name}")
    print(f"checksums written: {checksums_path(args.raw_dir)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
