#!/usr/bin/env python
"""Run V0: one fly-controlled paddle vs. a reflecting wall (Stage 8; PLAN §29-33).

Closed loop per outer 20 ms tick (PLAN §14, §30): egocentric observation ->
retinal drive -> 20 ms neural advance -> signed decoder output -> paddle
velocity -> compact telemetry. Left side is the fly; the right wall simply
returns the ball; no AI opponent. Supports the black-screen sanity test
(PLAN §33, ``--blackout``) and the V0 acceptance criteria (PLAN §32).

Requires ``data/processed/decoder_neurons.json`` (created by Stage 6,
``scripts/calibrate_decoder.py``); until then this exits cleanly with that
message. A ``--record`` run writes a PLAN §46 run directory and prints it.

Usage (PLAN §59):
    python scripts/run_v0.py --game-seed 42 --brain-seed 1001 --record
    python scripts/run_v0.py --duration-s 2 --blackout      # §33 sanity run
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
        prog="run_v0.py",
        description="One-fly Pong vs. a reflecting wall (Stage 8, PLAN §29-33).",
    )
    parser.add_argument(
        "--game-seed", type=int, default=None,
        help="game seed (PLAN §39); default: config/pong.yaml game_seed",
    )
    parser.add_argument(
        "--brain-seed", type=int, default=None,
        help="brain seed for the single fly; default: config brain_a_seed",
    )
    parser.add_argument(
        "--duration-s", type=float, default=60.0,
        help="simulated seconds to run (V0 never scores; default 60)",
    )
    parser.add_argument(
        "--target-score", type=int, default=None,
        help="recorded target score value (V0 never awards points)",
    )
    parser.add_argument(
        "--record", action="store_true",
        help="write a PLAN §46 run directory and print its path",
    )
    parser.add_argument(
        "--blackout", action="store_true",
        help="PLAN §33 black-screen sanity run: zero visual drive all run",
    )
    parser.add_argument(
        "--pause-ticks", type=int, default=10,
        help="§37 simulated pause ticks after each miss (default 10 = 200 ms)",
    )
    parser.add_argument(
        "--config-dir", type=str, default=None,
        help="alternative config/ directory (defaults to the repo config)",
    )
    parser.add_argument(
        "--name", type=str, default="v0",
        help="run-directory name fragment when --record (default: v0)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.config_dir:
        os.environ["FLYPONG_CONFIG_DIR"] = str(
            Path(args.config_dir).expanduser().resolve()
        )

    # Import after the config-dir override so every config load honors it.
    from flypong.runtime.v0 import run_v0

    try:
        result = run_v0(
            duration_s=args.duration_s,
            game_seed=args.game_seed,
            brain_seed=args.brain_seed,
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
    print(
        f"V0 finished: {result.n_ticks} outer ticks, "
        f"{s['simulated_duration_s']:.2f} s simulated; "
        f"hits={s['hit_count']} misses={s['miss_count']} serves={s['serve_count']}"
    )
    if result.run_dir is not None:
        print(f"run dir: {result.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
