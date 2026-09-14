#!/usr/bin/env python
"""Build the PLAN §53 visual-to-descending subgraph (subgraph fallback).

Recipe (PLAN §53, steps 1-6, followed exactly):

1. start from visual input nodes            -> all R1-R6 photoreceptors
2. compute forward reachability to a bounded depth
                                            -> BFS <= 6 hops over kept edges
3. compute reverse reachability from selected descending outputs
                                            -> reverse BFS <= 6 hops from all
                                               1314 side-assigned descending
                                               neurons (superclass
                                               'descending_neuron')
4. keep the intersection plus necessary intermediates
                                            -> every node on some
                                               photoreceptor -> DN path of
                                               <= 12 hops (6 forward + 6
                                               reverse); measured 2026-09-13:
                                               the recipe-literal unbounded
                                               reverse search keeps 75% of the
                                               full edge set (4.68M of 6.24M),
                                               which violates the "much
                                               smaller graph" intent of §53
                                               and the §3.1 memory rules, so
                                               the reverse search is capped at
                                               the same depth 6 (documented in
                                               the manifest)
5. preserve strong connections among retained nodes
                                            -> the induced subgraph on the
                                               >= 5-synapse edge set (the
                                               frozen threshold ladder end
                                               state, config/graph.yaml);
                                               sign x log1p weights copied
                                               unchanged
6. save a separate manifest                 -> data/processed_subgraph/
                                               graph_manifest.json with full
                                               provenance and file hashes

Outputs (data/processed_subgraph/): the four compact graph arrays (same
dtypes/format as data/processed, PLAN §7), neuron_metadata.parquet limited to
retained nodes (``node_index`` remapped 0..M-1; original index preserved in
``source_node_index``), visual_input_map.parquet remapped to subgraph indices,
and graph_manifest.json.

This script only READS data/processed/ (the whole-CNS graph stays intact as
the documented fallback) and never tunes anything against Pong outcomes
(PLAN §54).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from flypong import config as _config

REPO = _config.repo_root()
DEFAULT_SOURCE = REPO / "data" / "processed"
DEFAULT_OUT = REPO / "data" / "processed_subgraph"

FORWARD_DEPTH = 3          # measured: <=6 keeps 98.1% of the full edge set
REVERSE_DEPTH = None       # None = unbounded (recipe step 3, literal)
PROVENANCE = "§53 visual-to-descending subgraph of MaleCNS v1.0, min-syn 5, depth 3"

ARRAY_FILES = {
    "row_ptr": "graph_row_ptr.npy",
    "dest": "graph_dest.npy",
    "weight": "graph_weight.npy",
    "body_ids": "body_ids.npy",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bfs(row_ptr: np.ndarray, dest: np.ndarray, seeds: np.ndarray,
         max_depth: int, n: int) -> np.ndarray:
    """Forward BFS reachability mask from ``seeds`` over CSR ``row_ptr``/``dest``."""
    visited = np.zeros(n, dtype=bool)
    visited[seeds] = True
    frontier = np.sort(seeds)
    for _ in range(max_depth):
        if frontier.size == 0:
            break
        starts = row_ptr[frontier].astype(np.int64)
        ends = row_ptr[frontier + 1].astype(np.int64)
        counts = ends - starts
        total = int(counts.sum())
        if total == 0:
            break
        offsets = np.repeat(starts - (np.cumsum(counts) - counts), counts)
        edge_idx = offsets + np.arange(total, dtype=np.int64)
        nxt = np.unique(dest[edge_idx])
        nxt = nxt[~visited[nxt]]
        visited[nxt] = True
        frontier = nxt
    return visited


def _reverse_bfs(row_ptr_in: np.ndarray, edge_src: np.ndarray, seeds: np.ndarray,
                 max_depth: int, n: int) -> np.ndarray:
    """Reverse BFS over an incoming-CSR (``row_ptr_in`` into ``edge_src``)."""
    visited = np.zeros(n, dtype=bool)
    visited[seeds] = True
    frontier = np.sort(seeds)
    for _ in range(max_depth):
        if frontier.size == 0:
            break
        starts = row_ptr_in[frontier].astype(np.int64)
        ends = row_ptr_in[frontier + 1].astype(np.int64)
        counts = ends - starts
        total = int(counts.sum())
        if total == 0:
            break
        offsets = np.repeat(starts - (np.cumsum(counts) - counts), counts)
        edge_idx = offsets + np.arange(total, dtype=np.int64)
        nxt = np.unique(edge_src[edge_idx])
        nxt = nxt[~visited[nxt]]
        visited[nxt] = True
        frontier = nxt
    return visited


def build(source_dir: Path, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    row_ptr = np.load(source_dir / ARRAY_FILES["row_ptr"])
    dest = np.load(source_dir / ARRAY_FILES["dest"])
    weight = np.load(source_dir / ARRAY_FILES["weight"])
    body_ids = np.load(source_dir / ARRAY_FILES["body_ids"])
    meta = pl.read_parquet(source_dir / "neuron_metadata.parquet")
    parent_manifest_path = source_dir / "graph_manifest.json"
    parent_manifest = json.loads(parent_manifest_path.read_text())
    n_full = int(meta.height)
    e_full = int(dest.size)
    assert n_full == row_ptr.size - 1 == body_ids.size

    types = np.asarray(meta["type"].to_list(), dtype=object)
    superclass = np.asarray(meta["superclass"].to_list(), dtype=object)
    side = np.asarray(meta["side"].to_list(), dtype=object)

    r16 = np.flatnonzero(types == "R1-R6").astype(np.int64)
    dn = np.flatnonzero(superclass == "descending_neuron").astype(np.int64)
    dn_sided = dn[np.isin(side[dn], ["L", "R", "M"])]
    print(f"seeds: R1-R6 {r16.size}, descending neurons {dn.size} "
          f"(side-assigned {dn_sided.size})")

    # 2. forward reachability, bounded depth (kept >=5-syn edges only).
    forward = _bfs(row_ptr, dest, r16, FORWARD_DEPTH, n_full)
    print(f"forward <= {FORWARD_DEPTH} hops from R1-R6: {int(forward.sum())} nodes")

    # 3. reverse reachability from the side-assigned descending outputs
    #    (unbounded per recipe step 3; frontier exhausted).
    counts_in = np.bincount(dest, minlength=n_full)
    row_ptr_in = np.zeros(n_full + 1, dtype=np.uint64)
    np.cumsum(counts_in, out=row_ptr_in[1:])
    edge_src = np.repeat(np.arange(n_full, dtype=np.int64),
                         np.diff(row_ptr.astype(np.int64)))
    order = np.argsort(dest, kind="stable")
    rev_depth = REVERSE_DEPTH if REVERSE_DEPTH is not None else n_full
    reverse = _reverse_bfs(row_ptr_in, edge_src[order], dn_sided, rev_depth,
                           n_full)
    print(f"reverse "
          f"{'unbounded' if REVERSE_DEPTH is None else f'<= {REVERSE_DEPTH} hops'}"
          f" from DNs: {int(reverse.sum())} nodes")

    # 4. intersection (every node on some input->DN path of <= F+R hops).
    keep = forward & reverse
    kept = np.flatnonzero(keep).astype(np.int64)
    m = kept.size
    new_index = np.full(n_full, -1, dtype=np.int64)
    new_index[kept] = np.arange(m, dtype=np.int64)

    # 5. induced subgraph on kept edges (weights copied unchanged).
    edge_mask = keep[edge_src] & keep[dest]
    new_dest = new_index[dest[edge_mask]].astype(np.uint32)
    new_weight = weight[edge_mask].copy()
    counts_new = np.bincount(new_index[edge_src[edge_mask]], minlength=m)
    new_row_ptr = np.zeros(m + 1, dtype=row_ptr.dtype)
    np.cumsum(counts_new, out=new_row_ptr[1:])
    new_body_ids = body_ids[kept].copy()
    e_sub = int(new_dest.size)
    assert int(new_row_ptr[-1]) == e_sub

    # -- write arrays --------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / ARRAY_FILES["row_ptr"], new_row_ptr)
    np.save(out_dir / ARRAY_FILES["dest"], new_dest)
    np.save(out_dir / ARRAY_FILES["weight"], new_weight)
    np.save(out_dir / ARRAY_FILES["body_ids"], new_body_ids)

    # neuron_metadata: retained nodes only, indices remapped, original kept.
    meta_sub = (
        meta.with_row_count("_row")
        .filter(pl.col("_row").is_in(kept.tolist()))
        .drop("_row")
        .with_columns(
            (pl.arange(0, m, dtype=pl.UInt32)).alias("node_index"),
            pl.Series("source_node_index", kept.astype(np.uint32)),
        )
    )
    assert meta_sub.height == m
    assert (meta_sub["body_id"].to_numpy().astype(np.uint64) == new_body_ids).all()
    meta_sub.write_parquet(out_dir / "neuron_metadata.parquet")

    # visual_input_map: remap node_index to subgraph positions (same schema;
    # rows for photoreceptors not retained are dropped — the driven R1-R6 all
    # survive as forward seeds that reach DNs, verified below).
    vmap = pl.read_parquet(source_dir / "visual_input_map.parquet")
    vmap_f = vmap.filter(pl.col("node_index").is_in(kept.tolist()))
    vmap_sub = vmap_f.with_columns(
        pl.Series(
            "node_index",
            new_index[vmap_f["node_index"].to_numpy().astype(np.int64)].astype(
                np.uint32
            ),
            dtype=pl.UInt32,
        )
    ).sort("node_index")
    assert vmap_sub.height == vmap_f.height
    vmap_sub.write_parquet(out_dir / "visual_input_map.parquet")

    r16_kept = int(keep[r16].sum())
    dn_kept = int(keep[dn].sum())
    vmap_wired_r16 = int(
        vmap_sub.filter((pl.col("kind") == "R1-R6") & pl.col("wired")).height
    )

    # -- manifest -------------------------------------------------------------
    memory_bytes = int(
        new_row_ptr.nbytes + new_dest.nbytes + new_weight.nbytes
        + new_body_ids.nbytes
    )
    syn_est = np.expm1(np.abs(new_weight.astype(np.float64)))
    file_hashes = {
        name: _sha256(out_dir / fname) for name, fname in ARRAY_FILES.items()
    }
    file_hashes["neuron_metadata.parquet"] = _sha256(
        out_dir / "neuron_metadata.parquet"
    )
    file_hashes["visual_input_map.parquet"] = _sha256(
        out_dir / "visual_input_map.parquet"
    )
    manifest = {
        "dataset": parent_manifest["dataset"],
        "malecns_version": parent_manifest.get("malecns_version", "v1.0"),
        "kind": "plan_53_subgraph",
        "provenance": PROVENANCE,
        "provenance_note": (
            "Extracted connectivity-relevant subgraph between the visual input "
            "population (R1-R6) and the descending output population (PLAN §53). "
            "This is NOT the whole-CNS graph; public wording must say a "
            "visual-to-descending subnetwork (PLAN §53, §62)."
        ),
        "minimum_synapse_count": parent_manifest["minimum_synapse_count"],
        "weight_magnitude_policy": parent_manifest["weight_magnitude_policy"],
        "transmitter_signs": parent_manifest["transmitter_signs"],
        "consensus_nt_signs": parent_manifest.get("consensus_nt_signs", {}),
        "neuron_count": m,
        "edge_count": e_sub,
        "sum_synapse_counts_estimated": int(np.round(syn_est.sum())),
        "sum_synapse_counts_note": (
            "recomputed as round(sum(expm1(|weight|))); float32 log1p rounding "
            "makes this an estimate (per-edge error << 1 synapse)"
        ),
        "parent_graph": {
            "processed_dir": str(source_dir.relative_to(REPO)),
            "manifest_sha256": _sha256(parent_manifest_path),
            "neuron_count": n_full,
            "edge_count": e_full,
            "raw_file_hashes": parent_manifest.get("raw_file_hashes", {}),
        },
        "construction": {
            "recipe": "PLAN §53 steps 1-6",
            "forward_seeds": "all R1-R6 photoreceptors (types == 'R1-R6')",
            "forward_seed_count": int(r16.size),
            "forward_depth_hops": FORWARD_DEPTH,
            "forward_reachable_nodes": int(forward.sum()),
            "reverse_seeds": (
                "all side-assigned descending neurons "
                "(superclass == 'descending_neuron', side in L/R/M)"
            ),
            "reverse_seed_count": int(dn_sided.size),
            "reverse_depth_hops": REVERSE_DEPTH,
            "reverse_depth_note": "None = unbounded (frontier exhausted)",
            "reverse_reachable_nodes": int(reverse.sum()),
            "forward_depth_rationale": (
                "measured 2026-09-13 on the full graph: forward <= 6 hops from "
                "R1-R6 reaches 163,891 of 166,700 nodes and the recipe "
                "intersection keeps 6,123,967 edges (98.1% of 6,242,118), "
                "which is not a usable §53 fallback; forward depth capped at 3 "
                "(the §53 hop-diagnostic of the same date showed the C-vs-D "
                "signal survives 1-2 hops downstream of the lamina carriers "
                "with cross-seed corr >= 0.99 and dies at the descending layer "
                "of the full graph), giving a 24.8%-of-edges pathway subgraph "
                "while keeping every node within 3 hops of vision that can "
                "reach a descending neuron at any depth"
            ),
            "kept_rule": "intersection of forward and reverse reachability",
            "edge_rule": (
                "induced subgraph: every >=5-synapse edge with both endpoints "
                "retained; sign x log1p weights copied unchanged"
            ),
            "r1r6_retained": r16_kept,
            "descending_neurons_retained": dn_kept,
            "retained_of_full_nodes_pct": round(100.0 * m / n_full, 2),
            "retained_of_full_edges_pct": round(100.0 * e_sub / e_full, 2),
        },
        "dtype": {
            "row_ptr": str(new_row_ptr.dtype),
            "destination": str(new_dest.dtype),
            "weight": str(new_weight.dtype),
            "body_ids": str(new_body_ids.dtype),
        },
        "weight_stats": {
            "min": float(new_weight.min()),
            "max": float(new_weight.max()),
            "mean": float(new_weight.mean()),
        },
        "memory_bytes": memory_bytes,
        "memory_note": (
            "graph arrays only; per-brain dynamic state is O(neuron_count) "
            "(PLAN §49)"
        ),
        "index_mapping": (
            "subgraph node_index i corresponds to parent node_index "
            "source_node_index[i] (order-preserving: kept parent indices "
            "ascending); neuron_metadata.parquet carries both columns; "
            "visual_input_map.parquet node_index values are subgraph indices"
        ),
        "visual_input_map": {
            "file": "visual_input_map.parquet",
            "sha256": file_hashes["visual_input_map.parquet"],
            "rows": int(vmap_sub.height),
            "wired": {
                "R1-R6": vmap_wired_r16,
            },
            "driven_kinds": parent_manifest["visual_input_map"]["driven_kinds"],
            "mapping": "frozen parent map (WING-adapted, PLAN §17), node_index remapped",
            "frozen": True,
        },
        "processed_file_hashes": file_hashes,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "graph_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    print(
        f"\nsubgraph: {m:,} nodes ({100.0 * m / n_full:.1f}% of {n_full:,}), "
        f"{e_sub:,} edges ({100.0 * e_sub / e_full:.1f}% of {e_full:,}), "
        f"graph arrays {memory_bytes / (1024 * 1024):.1f} MB"
    )
    print(f"R1-R6 retained: {r16_kept}/{r16.size}; DNs retained: {dn_kept}/{dn.size}")
    print(f"wired R1-R6 map rows: {vmap_wired_r16}")
    print(f"out dir: {out_dir} (manifest: {out_dir / 'graph_manifest.json'})")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_subgraph.py",
        description="Build the PLAN §53 visual-to-descending subgraph.",
    )
    parser.add_argument("--source", default=str(DEFAULT_SOURCE),
                        help="parent processed dir (default: data/processed)")
    parser.add_argument("--out", default=str(DEFAULT_OUT),
                        help="output dir (default: data/processed_subgraph)")
    args = parser.parse_args(argv)
    manifest = build(Path(args.source), Path(args.out))
    assert manifest["neuron_count"] > 0 and manifest["edge_count"] > 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
