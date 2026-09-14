#!/usr/bin/env python
"""Replay a recorded run in the local Pygame window (Stage 10; PLAN §41, §45, §63).

Consumes a PLAN §46 run directory (``runs/<run_id>/``: ticks.npz + config +
summary + provenance) and renders the spectator layout: title score row,
court with paddles and ball, per-fly eye views (the exact injected visual
stimulus), L/R output rates, signed commands, optional sampled-activity
raster band, and the §63 caption. The replay renderer never influences the
simulation, and replayed coordinates are exactly the saved simulation
coordinates (PLAN §48, §56.12).

Usage:
    python scripts/render_run.py runs/<run_id>                # interactive window
    python scripts/render_run.py runs/<run_id> --fps 60       # faster playback
    python scripts/render_run.py runs/<run_id> --frames-out DIR --step 10
                                                              # headless PNG dump

Interactive controls: space pause/resume, <-/-> step one tick, +/- speed,
ESC quit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flypong.runtime.recorder import RunRecorder  # noqa: E402
from flypong.runtime.replay import DEFAULT_FPS, ReplayWindow  # noqa: E402


def _parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = text.lower().split("x", 1)
        size = (int(w), int(h))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--size must look like 960x640, got {text!r}"
        ) from exc
    if size[0] < 320 or size[1] < 240:
        raise argparse.ArgumentTypeError(f"--size too small: {size}")
    return size


def _print_run_summary(run) -> None:
    """Print the §49-style measured summary of the run before playing."""
    s = run.summary
    prov = run.provenance
    ticks = int(s.get("outer_ticks", run.n_ticks))
    duration = float(s.get("simulated_duration_s", 0.0))
    score_a = int(s.get("score_a", 0))
    score_b = int(s.get("score_b", 0))
    target = run.pong_config.get("target_score", "?")
    wall = s.get("wall_clock_s")
    rate = s.get("sim_s_per_wall_s")
    fps = run.game_hz

    print("Fly Pong — recorded run")
    print(f"  run:          {run.run_dir}")
    version = s.get("version_label") or run.config.get("run", {}).get("version_label")
    if version:
        print(f"  version:      {version}")
    print(f"  ticks:        {ticks} outer ticks")
    print(f"  duration:     {duration:.2f} s simulated")
    print(f"  score:        Fly A {score_a} — {score_b} Fly B   (target {target})")
    print(
        "  hits/misses/serves: "
        f"{s.get('hit_count', '?')} / {s.get('miss_count', '?')} / {s.get('serve_count', '?')}"
    )
    if wall is not None:
        tail = f"  ({rate} sim s per wall s)" if rate is not None else ""
        print(f"  wall clock:   {float(wall):.1f} s{tail}")
    if fps is not None:
        print(f"  playback:     {fps:g} Hz recorded game rate (default fps)")
    sets = sorted(run.sampled_activity)
    if sets:
        print(f"  activity sets: {', '.join(sets)}")
    commit = prov.get("git_commit", "unknown")
    print(f"  git commit:   {commit}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="render_run.py",
        description="Replay a recorded run (offline replay of the genuine simulation).",
    )
    parser.add_argument("run_dir", help="Path to runs/<run_id> to replay.")
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help=f"Playback frames per second (default: recorded game_hz, else {DEFAULT_FPS:g}).",
    )
    parser.add_argument(
        "--frames-out",
        metavar="DIR",
        default=None,
        help="Headless mode: write frame_<tick>.png files for the selected ticks "
        "using the SDL dummy video driver, then exit.",
    )
    parser.add_argument("--start", type=int, default=0, help="First tick to render (default 0).")
    parser.add_argument(
        "--stop",
        type=int,
        default=None,
        help="Stop tick (exclusive; default: end of run).",
    )
    parser.add_argument("--step", type=int, default=1, help="Tick stride (default 1).")
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Interactive playback speed multiplier (default 1.0 = one tick per frame).",
    )
    parser.add_argument(
        "--size",
        type=_parse_size,
        default=(960, 640),
        help="Window size WxH (default 960x640).",
    )
    parser.add_argument(
        "--raster",
        metavar="SET",
        default=None,
        help="sampled_activity set name for the raster band (default: first set).",
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print(f"render_run: run directory not found: {run_dir}", file=sys.stderr)
        return 2

    try:
        run = RunRecorder.load(run_dir)
    except FileNotFoundError as exc:
        print(f"render_run: {exc}", file=sys.stderr)
        return 2

    _print_run_summary(run)

    try:
        window = ReplayWindow(
            run,
            fps=args.fps,
            speed=args.speed,
            size=args.size,
            start=args.start,
            stop=args.stop,
            step=args.step,
            raster_set=args.raster,
        )
    except (ValueError, KeyError) as exc:
        print(f"render_run: {exc}", file=sys.stderr)
        return 2

    if args.frames_out is not None:
        paths = window.dump_frames(args.frames_out, start=args.start, stop=args.stop, step=args.step)
        print(f"render_run: wrote {len(paths)} frames to {Path(args.frames_out).resolve()}")
        for p in paths:
            print(f"  {p}")
        return 0

    try:
        window.play()
    except Exception as exc:  # pygame.error and friends when headless
        print(
            f"render_run: could not open a display window ({exc}).\n"
            "Use --frames-out DIR for headless rendering.",
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
