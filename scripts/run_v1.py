#!/usr/bin/env python
"""Run V1: fly-vs-fly Pong, two brain states on one shared graph (Stage 12; PLAN §34-38).

Both brains share the same immutable graph, neural parameters, visual
encoder, decoder configuration, and game rules; each has its own dynamic
state, observation, and seed (PLAN §34-39). Fly B's observation is mirrored
in the observation transform (PLAN §35); both use the identical decoder.
Brains are never reset between points — a brief simulated pause with blank
visual drive lets neural state decay (PLAN §37, ``--pause-ticks``). The match
ends at ``--target-score`` (frozen default 5). Offline simulation; results
are recorded for replay (PLAN §13, §41, §45).

Requires ``data/processed/decoder_neurons.json`` (created by Stage 6,
``scripts/calibrate_decoder.py``); until then this exits cleanly with that
message. A ``--record`` run writes a PLAN §46 run directory and prints it.

Usage (PLAN §59):
    python scripts/run_v1.py --game-seed 42 --brain-a-seed 1001 \\
        --brain-b-seed 2001 --target-score 5 --record
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_v1.py",
        description="Two-fly Pong on one shared connectome graph (Stage 12, PLAN §34-38).",
    )
    parser.add_argument(
        "--game-seed", type=int, default=None,
        help="game seed (PLAN §39); default: config/pong.yaml game_seed",
    )
    parser.add_argument(
        "--brain-a-seed", type=int, default=None,
        help="fly A brain seed; default: config brain_a_seed",
    )
    parser.add_argument(
        "--brain-b-seed", type=int, default=None,
        help="fly B brain seed; default: config brain_b_seed",
    )
    parser.add_argument(
        "--target-score", type=int, default=None,
        help="first-to score that ends the match; default: frozen config value (5)",
    )
    parser.add_argument(
        "--duration-s", type=float, default=None,
        help="optional simulated-time cap; default: run until the match ends",
    )
    parser.add_argument(
        "--record", action="store_true",
        help="write a PLAN §46 run directory and print its path",
    )
    parser.add_argument(
        "--blackout", action="store_true",
        help="zero visual drive for BOTH flies all run (visual-pathway sanity)",
    )
    parser.add_argument(
        "--pause-ticks", type=int, default=10,
        help="§37 simulated pause ticks between points (default 10 = 200 ms)",
    )
    parser.add_argument(
        "--config-dir", type=str, default=None,
        help="alternative config/ directory (defaults to the repo config)",
    )
    parser.add_argument(
        "--name", type=str, default="v1",
        help="run-directory name fragment when --record (default: v1)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.config_dir:
        os.environ["FLYPONG_CONFIG_DIR"] = str(
            Path(args.config_dir).expanduser().resolve()
        )

    # Import after the config-dir override so every config load honors it.
    from flypong.runtime.v1 import run_v1

    try:
        result = run_v1(
            duration_s=args.duration_s,
            game_seed=args.game_seed,
            brain_a_seed=args.brain_a_seed,
            brain_b_seed=args.brain_b_seed,
            target_score=args.target_score,
            record=args.record,
            blackout=args.blackout,
            pause_ticks=args.pause_ticks,
            name=args.name,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    s = result.summary
    winner = f" winner={s['winner']}" if s.get("winner") else ""
    print(
        f"V1 finished: {result.n_ticks} outer ticks, "
        f"{s['simulated_duration_s']:.2f} s simulated; "
        f"score {s['score_a']}-{s['score_b']}{winner}; "
        f"hits={s['hit_count']} misses={s['miss_count']} serves={s['serve_count']}"
    )
    if result.run_dir is not None:
        print(f"run dir: {result.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
