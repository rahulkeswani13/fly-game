#!/usr/bin/env python
"""Preprocess MaleCNS raw data into the compact CSR graph (Stage 2; PLAN §5, §8, §9).

Pipeline (PLAN §8): verify raw source files exist -> print source file sizes
-> compute hashes -> load neuron annotations -> define the retained neuronal
population -> construct body_id -> node_index -> stream connectivity ->
remove edges whose endpoints are not retained -> apply --min-synapses ->
determine presynaptic sign/weight (frozen policies: PLAN §10, §10.1) -> sort
by source node -> build CSR arrays -> save arrays + metadata + manifest ->
release all raw tables and exit.

Runs as a separate process from any simulation (PLAN §5) and respects the
8 GB memory-safety rules (PLAN §9); measured stats are printed at the end
(PLAN §49: never guess silently — measure).

Usage::

    python scripts/prepare_data.py --min-synapses 5
    python scripts/prepare_data.py --skip-download
    python scripts/prepare_data.py --validate-full   # min-1 acceptance check

Exit code is nonzero on any assertion/verification failure.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from flypong import config
from flypong.connectome import preprocess
from flypong.connectome.download import ensure_raw, file_sha256
from flypong.logging_util import get_logger

log = get_logger(__name__)

_MIB = 1024 * 1024


def _print_summary(stats: dict) -> None:
    """Measured stats, PLAN §49 style: print, never guess."""
    ann_stats = stats["annotation_stats"]
    photo = ann_stats["photoreceptor_counts"]
    print(
        """
Dataset
-------"""
    )
    print(f"  version:            MaleCNS {stats.get('malecns_version', 'v1.0')}")
    print(f"  neurons retained:   {stats['neuron_count']:,} ({ann_stats['retention_rule']})")
    print(f"  photoreceptors:     R1-R6 {photo['R1-R6']:,} / R8p {photo['R8p']:,} / R8y {photo['R8y']:,}")
    print(f"  descending neurons: {ann_stats['n_descending_neurons']:,}")
    print(f"  edges retained:     {stats['edge_count']:,}")
    print(f"  synapses retained:  {stats['sum_synapse_counts']:,}")
    print(f"  min synapses:       {stats['minimum_synapse_count']}")
    print(f"  weight policy:      {stats['weight_magnitude_policy']}")
    print(
        "  weight range:       {:.3f} .. {:.3f} (mean {:.3f})".format(
            stats["weight_min"], stats["weight_max"], stats["weight_mean"]
        )
    )
    print(
        """
Memory
------"""
    )
    print(f"  graph arrays:       {stats['graph_memory_bytes'] / _MIB:.1f} MiB")
    print(f"  peak RSS:           {stats['peak_rss_mb']} MiB (preprocessing)")
    print(f"  elapsed:            {stats['elapsed_s']} s")
    print(
        """
Files
-----"""
    )
    print(f"  processed dir:      {stats['processed_dir']}")
    print(f"  manifest:           {stats['manifest_path']}")


def _validate_full(raw_dir: Path) -> int:
    """min-synapses=1 acceptance check into a temp dir (never data/processed).

    Asserts the flm/WING ground truth for MaleCNS v1.0 minconf-0.5:
    166,700 neurons / 25,582,938 directed edges / 124,177,617 synapses over
    kept edges — proving this pipeline matches two independent
    implementations. The temp directory is deleted afterwards.
    """
    print(
        "validate-full: preprocessing with minimum_synapse_count=1 into a "
        "temporary directory ..."
    )
    temp_dir = tempfile.mkdtemp(prefix="flypong-min1-")
    try:
        stats = preprocess.build_graph(
            raw_dir, temp_dir, minimum_synapse_count=1
        )
        print(
            f"\nMeasured (min-synapses=1): "
            f"neurons={stats['neuron_count']:,} "
            f"edges={stats['edge_count']:,} "
            f"synapses={stats['sum_synapse_counts']:,} "
            f"peak_rss={stats['peak_rss_mb']} MiB"
        )
        print(f"Expected (ground truth: {preprocess.GROUND_TRUTH_SOURCE}):")
        print(
            f"  neurons={preprocess.EXPECTED_MIN1_NEURON_COUNT:,} "
            f"edges={preprocess.EXPECTED_MIN1_EDGE_COUNT:,} "
            f"synapses={preprocess.EXPECTED_MIN1_SYNAPSE_SUM:,}"
        )
        assert stats["neuron_count"] == preprocess.EXPECTED_MIN1_NEURON_COUNT, (
            f"neuron_count {stats['neuron_count']:,} != "
            f"{preprocess.EXPECTED_MIN1_NEURON_COUNT:,}"
        )
        assert stats["edge_count"] == preprocess.EXPECTED_MIN1_EDGE_COUNT, (
            f"edge_count {stats['edge_count']:,} != "
            f"{preprocess.EXPECTED_MIN1_EDGE_COUNT:,}"
        )
        assert (
            stats["sum_synapse_counts"] == preprocess.EXPECTED_MIN1_SYNAPSE_SUM
        ), (
            f"sum_synapse_counts {stats['sum_synapse_counts']:,} != "
            f"{preprocess.EXPECTED_MIN1_SYNAPSE_SUM:,}"
        )
        print("validate-full: PASS (matches both independent implementations)")
        return 0
    except AssertionError as exc:
        print(f"validate-full: FAIL — {exc}", file=sys.stderr)
        raise
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        print("validate-full: temporary directory removed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="prepare_data.py",
        description=(
            "Build the compact CSR graph + manifest from raw MaleCNS tables "
            "(Stage 2, PLAN §8)."
        ),
    )
    parser.add_argument(
        "--min-synapses",
        type=int,
        default=None,
        help=(
            "Retain directed edges with at least this many synapses "
            "(PLAN §3.2 ladder: 5 -> 4 -> 3). Default: config/graph.yaml "
            "minimum_synapse_count."
        ),
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help=(
            "Do not download; verify existing raw files only (nonzero exit "
            "if a file is missing or its sha256 mismatches)."
        ),
    )
    parser.add_argument(
        "--validate-full",
        action="store_true",
        help=(
            "Run the min-synapses=1 acceptance check against the flm/WING "
            "ground truth into a temporary directory (deleted afterwards) "
            "instead of writing data/processed."
        ),
    )
    parser.add_argument(
        "--raw-dir",
        default=None,
        help="Override the raw data directory (default: config/graph.yaml).",
    )
    parser.add_argument(
        "--processed-dir",
        default=None,
        help="Override the processed output directory (default: config/graph.yaml).",
    )
    args = parser.parse_args(argv)

    graph_cfg = config.load_yaml("graph")
    raw_dir = Path(args.raw_dir or graph_cfg.get("raw_dir", "data/raw"))
    processed_dir = Path(
        args.processed_dir or graph_cfg.get("processed_dir", "data/processed")
    )
    min_synapses = args.min_synapses
    if min_synapses is not None and min_synapses < 1:
        parser.error("--min-synapses must be >= 1")

    print(f"raw dir:       {raw_dir}")
    print(f"processed dir: {processed_dir}")

    # PLAN §8 steps 1-3: ensure + verify raw sources (idempotent).
    measured = ensure_raw(raw_dir, download=not args.skip_download)
    for name in sorted(measured):
        path = raw_dir / name
        print(
            f"raw ok: {name} ({path.stat().st_size:,} bytes, "
            f"sha256 {measured[name][:12]}...)"
        )

    if args.validate_full:
        return _validate_full(raw_dir)

    stats = preprocess.build_graph(
        raw_dir,
        processed_dir,
        minimum_synapse_count=min_synapses,
    )
    _print_summary(stats)

    # Final integrity spot-check on the written arrays (PLAN §56.1).
    import numpy as np

    row_ptr = np.load(processed_dir / "graph_row_ptr.npy", mmap_mode="r")
    dest = np.load(processed_dir / "graph_dest.npy", mmap_mode="r")
    weight = np.load(processed_dir / "graph_weight.npy", mmap_mode="r")
    assert row_ptr.dtype == np.uint64, f"row_ptr dtype {row_ptr.dtype}"
    assert dest.dtype == np.uint32, f"dest dtype {dest.dtype}"
    assert weight.dtype == np.float32, f"weight dtype {weight.dtype}"
    assert int(row_ptr[-1]) == stats["edge_count"], "row_ptr[-1] != edge_count"
    manifest_sha = file_sha256(processed_dir / "graph_manifest.json")
    print(f"manifest sha256: {manifest_sha[:12]}...")
    print("prepare_data: done.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as exc:
        print(f"prepare_data: FAILED — {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"prepare_data: FAILED — {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
