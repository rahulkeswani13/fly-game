"""Preprocess MaleCNS raw tables into compact CSR arrays (Stage 2).

Implements the PLAN §8 pipeline as a standalone process that exits before any
simulation starts (PLAN §5):

    verify raw files -> hash -> load annotations -> define retained population
    -> map body IDs to contiguous uint32 indices -> stream connectivity in
    record batches -> drop edges outside the retained population -> apply
    ``minimum_synapse_count`` -> assign signed weights (sign per PLAN §10
    transmitter policy, magnitude per the frozen §10.1 policy) -> stable-sort
    by source node -> build CSR arrays -> save arrays + metadata + manifest
    -> release all raw tables and exit.

Memory safety for 8 GB (PLAN §9): the 151.9M-row connectivity feather is
never materialized. Edges stream record-batch by record-batch via
``pyarrow.ipc.open_file`` over a memory map; per batch only three int64 numpy
views (body_pre, body_post, weight) exist. Kept edges accumulate in
preallocated growable numpy buffers (doubling growth, old buffers released
explicitly), then one stable argsort builds the CSR. Peak RSS is sampled with
psutil every batch and reported in the manifest.

Body IDs never pass through floating point (PLAN §7.1, §56.2): uint64 IDs,
uint32 node indices, uint32 destinations, float32 weights, uint64 row_ptr.

No game-aware logic of any kind (PLAN §1.2, §54).
"""

from __future__ import annotations

import gc
import json
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.ipc as ipc

from flypong import config
from flypong.connectome import annotations as ann
from flypong.connectome.download import RAW_FILES, file_sha256
from flypong.logging_util import get_logger

__all__ = [
    "EXPECTED_MIN1_EDGE_COUNT",
    "EXPECTED_MIN1_NEURON_COUNT",
    "EXPECTED_MIN1_SYNAPSE_SUM",
    "GROUND_TRUTH_SOURCE",
    "SUPPORTED_WEIGHT_POLICIES",
    "build_graph",
]

log = get_logger(__name__)

#: Raw connectivity file (the 1.05 GB one that must be streamed, PLAN §9).
EDGES_FILENAME = "connectome-weights-male-cns-v1.0-minconf-0.5.feather"

#: Required edge-table columns (docs/data_sources.md, verified from the file).
REQUIRED_EDGE_COLUMNS = ("body_pre", "body_post", "weight")

#: Weight-magnitude policies implemented (PLAN §10.1; frozen value: log1p).
SUPPORTED_WEIGHT_POLICIES = ("log1p",)

#: Cap for one in-memory batch: native record batches larger than this are
#: sliced into chunks of at most this many rows (transient footprint ~24 MB).
#: The real MaleCNS edges file stores 2,318 native batches of 65,536 rows
#: (≈1.5 MB each), so this cap rarely engages.
MAX_BATCH_ROWS = 1_000_000

#: Initial capacity of the growable kept-edge buffers (doubles as needed).
#: On the real dataset the kept fraction at minimum_synapse_count=1 is
#: 25,582,938 / 151,856,684 ≈ 16.8%, so the doubling path tops out at a
#: 32M-edge capacity (~384 MiB across the three buffers). Correctness never
#: depends on the initial size.
INITIAL_EDGE_CAPACITY = 1 << 21

_MIB = 1024 * 1024

# flm/WING ground truth for the min-synapses=1 acceptance check (task item 5;
# asserted by both reference implementations on MaleCNS v1.0 minconf-0.5).
EXPECTED_MIN1_NEURON_COUNT = 166_700
EXPECTED_MIN1_EDGE_COUNT = 25_582_938
EXPECTED_MIN1_SYNAPSE_SUM = 124_177_617
GROUND_TRUTH_SOURCE = (
    "flm scripts/prepare_graph.py and WING flywirehead/neural/connectome.py "
    "(independent MaleCNS v1.0 minconf-0.5 implementations)"
)


class _Growable:
    """Append-only numpy buffer with doubling growth (explicit frees).

    Keeps peak RSS bounded: growth allocates the new buffer, copies the used
    prefix, and drops the reference to the old one immediately.
    """

    __slots__ = ("_buf", "size")

    def __init__(self, dtype: np.dtype, capacity: int):
        self._buf = np.empty(max(int(capacity), 1), dtype=dtype)
        self.size = 0

    def append(self, values: np.ndarray) -> None:
        n = values.shape[0]
        needed = self.size + n
        buf = self._buf
        if needed > buf.shape[0]:
            new_cap = buf.shape[0]
            while new_cap < needed:
                new_cap *= 2
            grown = np.empty(new_cap, dtype=buf.dtype)
            grown[: self.size] = buf[: self.size]
            self._buf = grown  # old buffer dropped here (refcount)
            buf = grown
        buf[self.size : needed] = values
        self.size = needed

    def finalize(self) -> np.ndarray:
        """Return the used prefix as a compact owned array; free the rest."""
        buf = self._buf
        if self.size == buf.shape[0]:
            self._buf = np.empty(0, dtype=buf.dtype)
            return buf
        out = buf[: self.size].copy()
        self._buf = np.empty(0, dtype=buf.dtype)
        return out


def _magnitude(counts: np.ndarray, policy: str) -> np.ndarray:
    """Unsigned synapse counts -> float32 magnitudes per the frozen policy."""
    if policy == "log1p":
        # float64 for the log (exact for int64 inputs below 2**53), then a
        # single deterministic rounding to float32.
        return np.log1p(counts.astype(np.float64)).astype(np.float32)
    raise NotImplementedError(
        f"weight_magnitude_policy {policy!r} is not implemented; frozen "
        f"policy is 'log1p' (config/graph.yaml, PLAN §10.1)"
    )


def _nt_sign(nt: str, signs: Mapping[str, float]) -> float:
    """Resolve one consensus NT string to a sign per the frozen policy.

    Exact match against the ``transmitter_signs`` config keys; anything else
    (``unclear``, modulators such as dopamine/octopamine/serotonin, missing
    values) falls back to the documented ``unknown`` sign — the same fixed
    approximation WING uses (docs/data_sources.md §10/§10.1).
    """
    key = (nt or "").strip().lower()
    if key in signs:
        return float(signs[key])
    return float(signs["unknown"])


def _node_sign_array(
    metadata, signs: Mapping[str, float]
) -> tuple[np.ndarray, dict[str, float]]:
    """Per-node float32 sign array (sign comes from the PRESYNAPTIC neuron).

    Returns the array plus the resolved per-NT sign map for the manifest.
    """
    if "unknown" not in signs:
        raise ValueError(
            "transmitter_signs must define the fallback key 'unknown' "
            "(config/brain.yaml, PLAN §10)"
        )
    values = sorted(metadata["consensus_nt"].unique().to_list())
    resolved = {v: _nt_sign(v, signs) for v in values}
    nt = metadata["consensus_nt"].to_numpy()
    node_sign = np.fromiter(
        (resolved[v] for v in nt), dtype=np.float32, count=len(nt)
    )
    return node_sign, resolved


def _raw_hashes(raw_dir: Path) -> dict[str, str]:
    """sha256 of every registered raw file (existence is an error)."""
    hashes = {}
    for spec in RAW_FILES:
        path = raw_dir / spec.name
        if not path.is_file():
            raise FileNotFoundError(
                f"raw file missing: {path} — run "
                f"`python -m flypong.connectome.download` first"
            )
        hashes[spec.name] = file_sha256(path)
    return hashes


def _edge_column(batch: pa.RecordBatch, index: int, name: str) -> np.ndarray:
    """Extract a non-null int64 numpy view for one edge column of a batch.

    zero-copy when possible; a float dtype would silently corrupt body IDs,
    so the schema is validated up front (PLAN §56.2).
    """
    col = batch.column(index)
    if col.null_count != 0:
        raise ValueError(f"edge column {name!r} contains nulls — invalid input")
    arr = col.to_numpy(zero_copy_only=True)
    if arr.dtype != np.int64:
        arr = arr.astype(np.int64)  # integer widening is exact
    return arr


def _iter_edge_batches(reader: ipc.RecordBatchFileReader):
    """Yield record batches one at a time without materializing the table.

    Iterates the file's native record batches (65,536 rows each on the real
    MaleCNS edges file); batches larger than MAX_BATCH_ROWS are sliced so the
    per-batch working set stays bounded (PLAN §9).
    """
    for i in range(reader.num_record_batches):
        batch = reader.get_batch(i)
        n = batch.num_rows
        if n <= MAX_BATCH_ROWS:
            yield batch
        else:
            for off in range(0, n, MAX_BATCH_ROWS):
                yield batch.slice(off, min(MAX_BATCH_ROWS, n - off))


def _stream_edges(
    edges_path: Path,
    body_ids: np.ndarray,
    minimum_synapse_count: int,
    node_sign: np.ndarray,
    policy: str,
    log_every: int,
    proc: psutil.Process,
):
    """Stream the connectivity feather; return kept-edge arrays + counters.

    Never materializes the 151.9M-row table (PLAN §9): iterates record
    batches, maps both endpoints through the sorted uint64 body-ID table,
    drops edges whose either endpoint is not a retained neuron, applies the
    min-synapse filter, and stores ``sign * magnitude`` float32 weights.
    """
    schema = None
    with pa.memory_map(str(edges_path), "rb") as source:
        reader = ipc.open_file(source)
        schema = reader.schema
        for name in REQUIRED_EDGE_COLUMNS:
            if name not in schema.names:
                raise ValueError(
                    f"edges file {edges_path} is missing required column "
                    f"{name!r} (found: {schema.names})"
                )
            field_type = schema.field(name).type
            if not pa.types.is_integer(field_type):
                raise ValueError(
                    f"edges column {name!r} has non-integer type "
                    f"{field_type} — body IDs and counts must stay integer "
                    f"(PLAN §56.2)"
                )
        i_pre = schema.get_field_index("body_pre")
        i_post = schema.get_field_index("body_post")
        i_weight = schema.get_field_index("weight")

        src_buf = _Growable(np.uint32, INITIAL_EDGE_CAPACITY)
        dst_buf = _Growable(np.uint32, INITIAL_EDGE_CAPACITY)
        w_buf = _Growable(np.float32, INITIAL_EDGE_CAPACITY)

        rows_scanned = 0
        rows_kept = 0
        synapse_sum = 0
        n_batches = 0
        peak_rss = proc.memory_info().rss
        t_stream = time.perf_counter()

        for batch in _iter_edge_batches(reader):
            pre = _edge_column(batch, i_pre, "body_pre")
            post = _edge_column(batch, i_post, "body_post")
            weight = _edge_column(batch, i_weight, "weight")
            rows_scanned += batch.num_rows

            idx_pre, ok_pre = ann.map_body_ids(body_ids, pre)
            idx_post, ok_post = ann.map_body_ids(body_ids, post)
            keep = ok_pre & ok_post & (weight >= minimum_synapse_count)
            k = int(np.count_nonzero(keep))
            if k:
                src = idx_pre[keep].astype(np.uint32)
                dst = idx_post[keep].astype(np.uint32)
                kept_counts = weight[keep]
                magnitude = _magnitude(kept_counts, policy)
                signed = magnitude * node_sign[src]  # float32 * float32
                src_buf.append(src)
                dst_buf.append(dst)
                w_buf.append(signed)
                rows_kept += k
                synapse_sum += int(kept_counts.sum())

            n_batches += 1
            rss = proc.memory_info().rss
            if rss > peak_rss:
                peak_rss = rss
            if log_every and n_batches % log_every == 0:
                rate = rows_scanned / max(time.perf_counter() - t_stream, 1e-9)
                log.info(
                    "edges: batch %d | scanned %d rows, kept %d | "
                    "RSS %.1f MiB (peak %.1f) | %.0f rows/s",
                    n_batches, rows_scanned, rows_kept,
                    rss / _MIB, peak_rss / _MIB, rate,
                )

    log.info(
        "edge streaming done: %d batches, %d rows scanned, %d edges kept, "
        "%d synapses kept, peak RSS %.1f MiB",
        n_batches, rows_scanned, rows_kept, synapse_sum, peak_rss / _MIB,
    )
    return (
        src_buf.finalize(),
        dst_buf.finalize(),
        w_buf.finalize(),
        {
            "rows_scanned": rows_scanned,
            "rows_kept": rows_kept,
            "sum_synapse_counts": synapse_sum,
            "batches": n_batches,
            "stream_peak_rss_bytes": peak_rss,
        },
    )


def build_graph(
    raw_dir: str | Path,
    processed_dir: str | Path,
    *,
    minimum_synapse_count: int | None = None,
    weight_magnitude_policy: str | None = None,
    transmitter_signs: Mapping[str, float] | None = None,
    expected_neuron_count: int | None = None,
    log_every: int = 25,
) -> dict:
    """Run the full PLAN §8 pipeline; return measured stats.

    Reads frozen defaults from ``config/graph.yaml`` (threshold, weight
    policy, dataset name) and ``config/brain.yaml`` (transmitter signs) when
    not overridden. ``expected_neuron_count`` defaults to the flm/WING ground
    truth of 166,700 (pass a smaller number only for synthetic test data).
    Writes into ``processed_dir``:

    - ``graph_row_ptr.npy`` (uint64), ``graph_dest.npy`` (uint32),
      ``graph_weight.npy`` (float32), ``body_ids.npy`` (uint64),
      ``neuron_metadata.parquet``, ``graph_manifest.json``.
    """
    started = time.perf_counter()
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss

    def note_rss() -> float:
        nonlocal peak_rss
        rss = proc.memory_info().rss
        if rss > peak_rss:
            peak_rss = rss
        return rss

    graph_cfg = config.load_yaml("graph")
    brain_cfg = config.load_yaml("brain")

    if minimum_synapse_count is None:
        minimum_synapse_count = int(graph_cfg.get("minimum_synapse_count", 5))
    minimum_synapse_count = int(minimum_synapse_count)
    if minimum_synapse_count < 1:
        raise ValueError("minimum_synapse_count must be >= 1")

    policy = weight_magnitude_policy or str(
        graph_cfg.get("weight_magnitude_policy", "log1p")
    )
    if policy not in SUPPORTED_WEIGHT_POLICIES:
        raise NotImplementedError(
            f"weight_magnitude_policy {policy!r} not supported; frozen value "
            f"is 'log1p' (PLAN §10.1)"
        )

    signs = transmitter_signs if transmitter_signs is not None else brain_cfg.get(
        "transmitter_signs", {}
    )
    signs = {str(k).lower(): float(v) for k, v in dict(signs).items()}

    raw = Path(raw_dir)
    processed = Path(processed_dir)
    processed.mkdir(parents=True, exist_ok=True)

    # PLAN §8 steps 1-3: raw files exist + hashes.
    raw_file_hashes = _raw_hashes(raw)
    note_rss()
    for spec in RAW_FILES:
        path = raw / spec.name
        log.info(
            "raw: %s (%d bytes)", spec.name, path.stat().st_size
        )

    # PLAN §8 steps 4-6: retained population + body_id -> node_index.
    if expected_neuron_count is None:
        expected_neuron_count = ann.EXPECTED_RETAINED_COUNT
    retained = ann.load_retained_annotations(raw, expected_count=expected_neuron_count)
    body_ids = retained.body_ids
    n_neurons = int(body_ids.shape[0])
    ann.save_processed_annotations(retained, processed)
    node_sign, nt_sign_map = _node_sign_array(retained.metadata, signs)
    note_rss()

    # PLAN §8 steps 7-10: stream connectivity, filter, sign, magnitude.
    src, dst, weights, stream_stats = _stream_edges(
        raw / EDGES_FILENAME,
        body_ids,
        minimum_synapse_count,
        node_sign,
        policy,
        log_every,
        proc,
    )
    del node_sign
    n_edges = int(src.shape[0])
    note_rss()
    gc.collect()

    # PLAN §8 step 11: stable sort by source node (ties keep file order ->
    # deterministic output for identical inputs).
    order = np.argsort(src, kind="stable")
    src_sorted = src[order]
    del src
    dst_sorted = dst[order]
    del dst
    weights_sorted = weights[order]
    del weights, order
    gc.collect()

    # PLAN §8 step 12: CSR row pointers (uint64: E may exceed uint32).
    counts = np.bincount(src_sorted, minlength=n_neurons)
    row_ptr = np.zeros(n_neurons + 1, dtype=np.uint64)
    row_ptr[1:] = np.cumsum(counts.astype(np.uint64))
    del counts, src_sorted
    note_rss()
    gc.collect()

    # PLAN §8 steps 13-14: save compact arrays.
    row_ptr_path = processed / "graph_row_ptr.npy"
    dest_path = processed / "graph_dest.npy"
    weight_path = processed / "graph_weight.npy"
    np.save(row_ptr_path, row_ptr)
    np.save(dest_path, dst_sorted)
    np.save(weight_path, weights_sorted)

    if n_edges:
        weight_min = float(weights_sorted.min())
        weight_max = float(weights_sorted.max())
        weight_mean = float(np.mean(weights_sorted, dtype=np.float64))
    else:
        weight_min = weight_max = weight_mean = 0.0

    # PLAN §8 step 15: manifest (PLAN §8 fields + §10/§10.1 provenance).
    processed_files = {
        "graph_row_ptr.npy": row_ptr_path,
        "graph_dest.npy": dest_path,
        "graph_weight.npy": weight_path,
        "body_ids.npy": processed / "body_ids.npy",
        "neuron_metadata.parquet": processed / "neuron_metadata.parquet",
    }
    processed_file_hashes = {
        name: file_sha256(path) for name, path in sorted(processed_files.items())
    }
    annotations_name = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
    neurotransmitters_name = "body-neurotransmitters-male-cns-v1.0.feather"
    manifest = {
        "dataset": str(graph_cfg.get("dataset", "MaleCNS v1.0")),
        "malecns_version": "v1.0",
        "minimum_synapse_count": minimum_synapse_count,
        "neuron_count": n_neurons,
        "edge_count": n_edges,
        "sum_synapse_counts": int(stream_stats["sum_synapse_counts"]),
        "weight_magnitude_policy": policy,
        "transmitter_signs": signs,
        "consensus_nt_signs": nt_sign_map,
        "retention_rule": ann.RETENTION_RULE,
        "input_files": {
            "annotations": annotations_name,
            "neurotransmitters": neurotransmitters_name,
            "connectome_weights": EDGES_FILENAME,
        },
        "raw_file_hashes": raw_file_hashes,
        "processed_file_hashes": processed_file_hashes,
        "dtype": {
            "row_ptr": "uint64",
            "destination": "uint32",
            "weight": "float32",
            "body_ids": "uint64",
        },
        "weight_stats": {
            "min": weight_min,
            "max": weight_max,
            "mean": weight_mean,
        },
        "rows_scanned": int(stream_stats["rows_scanned"]),
        "peak_rss_mb": round(peak_rss / _MIB, 1),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path = processed / "graph_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")

    elapsed = time.perf_counter() - started
    graph_memory = int(
        row_ptr.nbytes + dst_sorted.nbytes + weights_sorted.nbytes
        + body_ids.nbytes
    )
    stats = {
        "minimum_synapse_count": minimum_synapse_count,
        "neuron_count": n_neurons,
        "edge_count": n_edges,
        "sum_synapse_counts": int(stream_stats["sum_synapse_counts"]),
        "rows_scanned": int(stream_stats["rows_scanned"]),
        "batches": int(stream_stats["batches"]),
        "weight_min": weight_min,
        "weight_max": weight_max,
        "weight_mean": weight_mean,
        "graph_memory_bytes": graph_memory,
        "peak_rss_mb": round(peak_rss / _MIB, 1),
        "elapsed_s": round(elapsed, 1),
        "processed_dir": str(processed),
        "manifest_path": str(manifest_path),
        "annotation_stats": retained.stats,
        "weight_magnitude_policy": policy,
        "transmitter_signs": dict(signs),
    }
    log.info(
        "graph built: %d neurons, %d edges (min %d synapses), "
        "peak RSS %.1f MiB, %.1f s",
        n_neurons, n_edges, minimum_synapse_count, peak_rss / _MIB, elapsed,
    )
    # PLAN §8 step 16: everything large goes out of scope here; the caller
    # (a separate process, PLAN §5) exits before any simulation starts.
    return stats


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    """CLI entry: ``python -m flypong.connectome.preprocess``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="preprocess",
        description=(
            "Build compact CSR graph arrays + manifest from raw MaleCNS "
            "tables (Stage 2, PLAN §8)."
        ),
    )
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--min-synapses", type=int, default=None)
    args = parser.parse_args(argv)
    build_graph(
        args.raw_dir,
        args.processed_dir,
        minimum_synapse_count=args.min_synapses,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
