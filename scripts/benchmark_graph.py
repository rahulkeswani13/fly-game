#!/usr/bin/env python
"""Benchmark graph load and neural stepping throughput (Stage 3; PLAN §50).

Loads the processed graph, initializes one brain, simulates a fixed synthetic
stimulus (sustained injected current into a fixed 2,000-neuron sample),
and reports simulated milliseconds per wall-clock second; then initializes a
second brain sharing the same graph and repeats; then reports RAM usage
(psutil). stdout only (PLAN §50). The result decides whether V1 can preview
live or must always run offline (PLAN §41 Mode B).

Usage:
    .venv/bin/python scripts/benchmark_graph.py [--duration-ms 1000]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from flypong.brain.input import to_dense_current_from_config
from flypong.brain.state import BrainState
from flypong.config import load_config, repo_root
from flypong.connectome.graph import ConnectomeGraph

PROCESSED_DIR = repo_root() / "data" / "processed"

# Fixed benchmark stimulus (PLAN §39-style explicit seeds; §50 fixed stimulus).
DRIVE_SEED = 9000
DRIVE_N = 2_000
DRIVE_CURRENT = 12.0  # mV-equivalent injected current (~51 Hz per driven LIF)
SEED_A = 1042  # PLAN §39 example brain_a_seed
SEED_B = 2042  # PLAN §39 example brain_b_seed


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except ImportError:  # pragma: no cover - psutil is a hard dependency
        return float("nan")


def _brain_drive(graph: ConnectomeGraph, config) -> tuple[np.ndarray, np.ndarray]:
    """Fixed synthetic drive: seeded sample of 2,000 R1-R6 photoreceptors."""
    import polars as pl

    md = pl.read_parquet(PROCESSED_DIR / "neuron_metadata.parquet")
    r1r6 = (
        md.filter(pl.col("type") == "R1-R6")["node_index"]
        .to_numpy()
        .astype(np.int64)
    )
    rng = np.random.default_rng(DRIVE_SEED)
    chosen = np.sort(rng.choice(r1r6, size=DRIVE_N, replace=False))
    current = to_dense_current_from_config(
        graph.n_neurons, chosen, np.float32(DRIVE_CURRENT), config
    )
    return chosen, current


def _run(
    brains: list[BrainState],
    current: np.ndarray,
    duration_ms: float,
    tick_ms: float,
) -> float:
    """Simulate ``duration_ms`` in outer ticks on every brain; return wall s."""
    n_ticks = int(round(duration_ms / tick_ms))
    t0 = time.perf_counter()
    for _ in range(n_ticks):
        for brain in brains:
            brain.advance(tick_ms, current)
    return time.perf_counter() - t0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmark_graph.py",
        description="Benchmark graph/brain throughput and memory (Stage 3; PLAN §50).",
    )
    parser.add_argument(
        "--duration-ms",
        type=float,
        default=1000.0,
        help="simulated time per configuration, in ms (default 1000 = 1 s)",
    )
    parser.add_argument(
        "--tick-ms",
        type=float,
        default=20.0,
        help="outer-tick duration per advance() call (default 20 ms, PLAN §14)",
    )
    args = parser.parse_args(argv)

    config = load_config("brain")

    # 1. Load processed graph.
    t0 = time.perf_counter()
    graph = ConnectomeGraph.load(PROCESSED_DIR)
    load_wall = time.perf_counter() - t0
    d = graph.describe()

    print("Graph:")
    print(f"  neurons: {d['n_neurons']:,}")
    print(f"  edges:   {d['n_edges']:,}")
    print(
        "  arrays:  "
        f"row_ptr {d['dtypes']['row_ptr']}, dest {d['dtypes']['dest']}, "
        f"weight {d['dtypes']['weight']}, body_ids {d['dtypes']['body_ids']} "
        f"= {d['memory_bytes'] / (1024 * 1024):.1f} MB "
        f"(loaded in {load_wall:.2f} s)"
    )
    rss_graph = _rss_mb()
    print(f"RSS after graph: {rss_graph:.1f} MB")

    drive_indices, current = _brain_drive(graph, config)
    print(
        f"\nStimulus: injected_current {DRIVE_CURRENT:g} mV-equivalent into "
        f"{drive_indices.size:,} R1-R6 photoreceptors "
        f"(seed {DRIVE_SEED}), held constant per outer tick "
        f"({args.tick_ms:g} ms, {int(round(args.tick_ms / config['dt_ms']))} substeps)"
    )

    # 2-4. One brain: init + fixed-stimulus simulation.
    brain_a = BrainState(graph, config, seed=SEED_A)
    print("\nOne brain:")
    print(f"  state arrays: {brain_a.state_memory_bytes() / (1024 * 1024):.2f} MB")
    rss_one_state = _rss_mb()
    spikes_a_first = int(brain_a.total_spikes)
    wall_one = _run([brain_a], current, args.duration_ms, args.tick_ms)
    sim_ms_per_wall_s_one = args.duration_ms / wall_one * 1000.0
    print(f"  {args.duration_ms / 1000.0:.2f} simulated sec = {wall_one:.2f} wall sec")
    print(
        f"  -> {sim_ms_per_wall_s_one:,.0f} simulated ms per wall-second "
        f"({wall_one / (args.duration_ms / 1000.0):.2f} wall s per simulated s)"
    )
    print(f"  spikes: {int(brain_a.total_spikes):,} in one brain over the run")

    # 5-6. Second brain (shared graph, independent state), both advanced.
    brain_b = BrainState(graph, config, seed=SEED_B)
    rss_two_states = _rss_mb()
    wall_two = _run([brain_a, brain_b], current, args.duration_ms, args.tick_ms)
    sim_ms_per_wall_s_two = args.duration_ms / wall_two * 1000.0
    print("\nTwo brains (shared graph, independent states):")
    print(f"  {args.duration_ms / 1000.0:.2f} simulated sec = {wall_two:.2f} wall sec")
    print(
        f"  -> {sim_ms_per_wall_s_two:,.0f} simulated ms per wall-second "
        f"({wall_two / (args.duration_ms / 1000.0):.2f} wall s per simulated s)"
    )
    print(
        f"  spikes: {int(brain_a.total_spikes - spikes_a_first):,} (brain A) + "
        f"{int(brain_b.total_spikes):,} (brain B)"
    )

    # 7. Memory (PLAN §49-style block).
    print(f"\nRSS after graph: {rss_graph:.1f} MB")
    print(f"RSS after 1 state: {rss_one_state:.1f} MB")
    print(f"RSS after 2 states: {rss_two_states:.1f} MB")
    print(
        "Numeric-array footprint: graph "
        f"{graph.memory_bytes() / (1024 * 1024):.1f} MB (shared), "
        f"per-brain state {brain_a.state_memory_bytes() / (1024 * 1024):.2f} MB"
    )

    # Closed-loop extrapolation (PLAN §13: simulation need not be real-time;
    # a 20 s match = 20 simulated seconds per brain).
    wall_20s_two = wall_two * (20_000.0 / args.duration_ms)
    print(
        f"\nExtrapolation: 20 s Pong match (2 brains, 20 simulated s each) "
        f"~ {wall_20s_two:.0f} wall s (~{wall_20s_two / 60.0:.1f} min) "
        f"at this throughput"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
