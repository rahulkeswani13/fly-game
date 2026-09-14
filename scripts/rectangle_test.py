#!/usr/bin/env python
"""Stage 7 rectangle test (PLAN Stage 7, §25 — "the most important milestone").

A minimal offline diagnostic with NO ball physics and NO Pong env: a scripted
visual target drives the SAME egocentric visual path the closed loop uses
(``loop_common.outer_tick``: §16 error -> retina -> brain -> frozen
``SteeringDecoder``), and ONE rectangle's vertical motion is driven ONLY by
the decoded action, integrated with exactly the Pong paddle clamp (§26). The
rectangle's motion is the done-when: it must visibly depend on target
position THROUGH THE NEURAL NETWORK.

What is reused (nothing is forked)
----------------------------------
* The full PLAN §14 outer tick runs inside
  :func:`flypong.runtime.loop_common.outer_tick` — the same code path as
  V0/V1 — including the §24 anti-cheating boundary: the ONLY geometry the
  neural pipeline sees is the §16 error computed from the env state by
  ``raw_egocentric_error``. This script provides a duck-typed env
  (:class:`ScriptedTargetEnv`) whose state encodes the scripted target as
  ``ball_y - paddle_a_y = script_e * view_span``; the env is never stepped
  meaningfully (``step`` ignores the action — there is no physics on
  purpose) and the rectangle is integrated OUTSIDE the env from the recorded
  action with the same ``clamp_paddle_y`` + ``paddle_max_speed`` the real
  paddle uses.
* The blackout control (PLAN §33/§37 mechanism): control-run ticks run with
  ``TickParams(blackout=True)`` — every tick is a blank-drive tick, the
  retina is fed a black image (under the frozen ``dark_on_background``
  encoder that is the no-target steady state: uniform tonic background, no
  target contrast) while brains/decoders advance unchanged. This is exactly
  the repo's established §33 sanity pattern: run the SAME configuration
  twice and compare behavior.

Scripted trajectory (documented constant; ``--duration-s`` scales it)
---------------------------------------------------------------------
hold far left 3 s -> sweep to far right 2 s -> hold far right 3 s -> sweep
back to far left 2 s -> hold far left 2 s  (12 s visible)  then a 2 s
TARGET-INVISIBLE blackout tail whose counterfactual script (hold left 0.5 s
-> sweep to right 1 s -> hold right 0.5 s) continues underneath it.

Sign convention (documented ONCE; matches §16/§35 and the runtime)
------------------------------------------------------------------
* ``script_e`` is the normalized §16 error: ``e = clip(error / view_span)``,
  ``e > 0`` = target on the RIGHT of the fly's visual field (and in Pong
  terms the ball ABOVE the paddle), ``e < 0`` = left/below. On every
  non-blank tick the recorded ``target_x`` equals ``script_e`` (|e| <= 1
  never clips); on blank ticks ``target_x`` carries the 0.0 sentinel, so the
  correlations below use ``script_target_x``.
* ``SteeringDecoder.update`` returns positive when the RIGHT population
  dominates ("steer right", ``flypong/brain/decoder.py``).
* ``loop_common.ACTION_SIGN = +1`` maps positive action to paddle velocity
  toward +y (up on screen), which is the coherent closed-loop sign.
* Therefore the EXPECTED correlation between target x and rectangle velocity
  is POSITIVE: target right/above -> rectangle moves up, target left/below ->
  rectangle moves down. §35 mirroring is irrelevant here (this test runs the
  Fly A unmirrored view) but sign-safe: ``render(-e, mirrored=True) ==
  render(e)`` bitwise, so a mirrored fly receives the identical drive.

Done-when metrics (pre-registered thresholds; honest pass/fail, never tuned)
----------------------------------------------------------------------------
(a) Pearson correlation between target x (``script_target_x``) and rectangle
    velocity over the visible ticks at the best lag in 0..500 ms (target
    leads): ``|r| >= 0.25`` with the documented POSITIVE sign.
(b) Mean rectangle velocity over the visible left-hold vs right-hold ticks:
    opposite signs (left-hold < 0 < right-hold).
(c) Blackout control — "collapse toward 0 relative to the visible segments":
    the SAME schedule is simulated a second time with the runtime's §33
    blackout mechanism active for the WHOLE run (same seeds, fresh state).
    The control correlation is ``|r|`` between the (invisible) scripted
    target and rectangle velocity over the whole blackout run, compared to
    the visible run's (a): pass when ``|r_blackout| < 0.5 * |r_visible|``.
    WHY A PAIRED RUN AND NOT ONLY THE 2 s TAIL: the tail correlation is
    confounded by the autonomous relaxation transient — after blackout onset
    the decoder state decays smoothly toward its no-target steady value, and
    that monotone drift correlates strongly with ANY smooth counterfactual
    (measured with a blind synthetic pipeline: |r| = 0.99). The paired-run
    control is dominated by the long no-target steady state, so the collapse
    (or its absence) is attributable to vision, not to drift. The 2 s tail
    correlation is still computed and reported below as ``c_tail`` with this
    caveat, for transparency.

Outputs
-------
* Offline simulation (PLAN §13 — wall time is irrelevant; nothing is
  real-time) recording per outer tick: script target, encoded target, action,
  rectangle y/velocity, L/R population rates, effective blank flag, segment
  index.
* ``--record-dir`` writes a run directory (default ``runs/rectangle_<ts>/``):
  ``summary.json`` (schedule, seeds, config hashes, metrics, done-when),
  ``ticks.npz`` (per-tick arrays for BOTH runs), and ``frames/*.png`` — one
  mid-segment PNG per schedule segment as visual evidence, rendered
  headlessly from the RECORDED data.
* ``--play`` opens a minimal pygame window that displays ONLY recorded data
  (never re-simulates): the moving target dot (top track), the rectangle
  (vertical track, up = +y), and the recorded action/rates. It works both on
  a fresh simulation and on a saved run directory:
  ``python scripts/rectangle_test.py runs/rectangle_<ts> --play``.

Usage
-----
    python scripts/rectangle_test.py --duration-s 14 --seed 1001 --record-dir
    python scripts/rectangle_test.py runs/rectangle_<ts> --play
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from flypong.config import load_yaml, repo_root
from flypong.pong.env import PongState
from flypong.pong.physics import clamp_paddle_y
from flypong.runtime import loop_common as lc

__all__ = [
    "SCHEDULE",
    "TOTAL_SCHEDULE_S",
    "MAX_LAG_S",
    "DONE_WHEN",
    "ScriptedTargetEnv",
    "build_schedule",
    "integrate_rect_y",
    "simulate_rectangle_test",
    "compute_metrics",
    "merge_blackout_control",
    "save_run",
    "load_run",
    "RectangleScene",
    "representative_frames",
    "main",
]

# ---------------------------------------------------------------------------
# Documented constants
# ---------------------------------------------------------------------------

#: The scripted target trajectory (documented constant, PLAN Stage 7). Each
#: entry: name, kind ("hold"/"sweep"), duration in simulated seconds, and the
#: normalized target x (``x`` for holds, ``x0``/``x1`` for sweeps). Entries
#: with ``blackout: True`` form the 2 s target-invisible tail of the visible
#: run; the trajectory below is the COUNTERFACTUAL used for the (secondary)
#: tail correlation reported there.
SCHEDULE: tuple[dict[str, Any], ...] = (
    {"name": "hold_left", "kind": "hold", "duration_s": 3.0, "x": -1.0},
    {
        "name": "sweep_left_to_right",
        "kind": "sweep",
        "duration_s": 2.0,
        "x0": -1.0,
        "x1": 1.0,
    },
    {"name": "hold_right", "kind": "hold", "duration_s": 3.0, "x": 1.0},
    {
        "name": "sweep_right_to_left",
        "kind": "sweep",
        "duration_s": 2.0,
        "x0": 1.0,
        "x1": -1.0,
    },
    {"name": "hold_left", "kind": "hold", "duration_s": 2.0, "x": -1.0},
    {
        "name": "blackout_hold_left",
        "kind": "hold",
        "duration_s": 0.5,
        "x": -1.0,
        "blackout": True,
    },
    {
        "name": "blackout_sweep_left_to_right",
        "kind": "sweep",
        "duration_s": 1.0,
        "x0": -1.0,
        "x1": 1.0,
        "blackout": True,
    },
    {
        "name": "blackout_hold_right",
        "kind": "hold",
        "duration_s": 0.5,
        "x": 1.0,
        "blackout": True,
    },
)

#: Total simulated seconds of the documented schedule (12 s visible + 2 s
#: blackout tail). ``--duration-s`` scales every segment by
#: ``duration_s / TOTAL_SCHEDULE_S``; the default IS the schedule constant.
TOTAL_SCHEDULE_S = sum(float(s["duration_s"]) for s in SCHEDULE)

#: Lag window for the target->velocity correlation scan (the decoder's
#: response delay is dominated by the 150 ms §23 smoothing; scan 0..500 ms).
MAX_LAG_S = 0.5

#: Pre-registered done-when thresholds (written here BEFORE any run; honest
#: pass/fail is recorded in summary.json, never tuned to make them pass).
DONE_WHEN = {
    "a_min_abs_corr": 0.25,        # (a) visible target->velocity coupling
    "a_expected_sign": +1,         # target right -> action + -> rectangle +y
    "b_opposite_signs": True,      # (b) left-hold vs right-hold mean velocity
    "c_max_ratio_to_visible": 0.5,  # (c) blackout-run corr collapses vs visible
}


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------


def build_schedule(dt_s: float, duration_s: float | None = None) -> dict[str, Any]:
    """Rasterize the documented schedule at the outer tick ``dt_s``.

    ``duration_s=None`` uses the full documented schedule
    (:data:`TOTAL_SCHEDULE_S`); otherwise every segment is scaled by
    ``duration_s / TOTAL_SCHEDULE_S`` (largest-remainder tick allocation so
    the total tick count is exact). Returns the per-tick script arrays plus
    the resolved segment table (tick ranges included).
    """
    dt_s = float(dt_s)
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be > 0, got {dt_s}")
    total_s = TOTAL_SCHEDULE_S if duration_s is None else float(duration_s)
    if total_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    scale = total_s / TOTAL_SCHEDULE_S
    n_total = max(1, int(round(total_s / dt_s)))

    # Largest-remainder allocation of ticks to segments (exact total).
    scaled = [float(s["duration_s"]) * scale for s in SCHEDULE]
    raw = [d / dt_s for d in scaled]
    ticks = [int(math.floor(r)) for r in raw]
    remainder = n_total - sum(ticks)
    order = sorted(range(len(SCHEDULE)), key=lambda i: (-(raw[i] - ticks[i]), i))
    for k in range(max(0, remainder)):
        ticks[order[k % len(order)]] += 1

    script = np.zeros(n_total, dtype=np.float64)
    blank_sched = np.zeros(n_total, dtype=bool)
    seg_idx = np.zeros(n_total, dtype=np.int16)
    segments: list[dict[str, Any]] = []
    start = 0
    for i, (spec, n_seg) in enumerate(zip(SCHEDULE, ticks)):
        stop = start + n_seg
        entry = {
            "name": str(spec["name"]),
            "kind": str(spec["kind"]),
            "duration_s_scaled": n_seg * dt_s,
            "blackout": bool(spec.get("blackout", False)),
            "tick_start": start,
            "tick_stop": stop,
            "t_start": start * dt_s,
            "t_stop": stop * dt_s,
        }
        if spec["kind"] == "hold":
            entry["x"] = float(spec["x"])
            script[start:stop] = entry["x"]
        elif spec["kind"] == "sweep":
            entry["x0"] = float(spec["x0"])
            entry["x1"] = float(spec["x1"])
            if n_seg > 0:
                frac = (np.arange(n_seg, dtype=np.float64) + 0.5) / n_seg
                script[start:stop] = entry["x0"] + frac * (entry["x1"] - entry["x0"])
        else:
            raise ValueError(f"unknown schedule kind {spec['kind']!r}")
        blank_sched[start:stop] = entry["blackout"]
        seg_idx[start:stop] = i
        segments.append(entry)
        start = stop
    assert start == n_total, "schedule tick allocation must cover every tick"
    return {
        "dt_s": dt_s,
        "duration_scale": scale,
        "n_ticks": n_total,
        "script_target_x": script,
        "blank": blank_sched,
        "segment_idx": seg_idx,
        "segments": segments,
    }


# ---------------------------------------------------------------------------
# Scripted-target env (duck-typed; NO physics)
# ---------------------------------------------------------------------------


class ScriptedTargetEnv:
    """Duck-typed env for the rectangle test — the §16 error IS the script.

    The neural pipeline only ever sees what
    ``loop_common.raw_egocentric_error`` reads from ``state``:
    ``ball_y - paddle_a_y``, which this env pins to ``script_e * view_span``
    so ``normalize_error`` reproduces the scripted normalized error exactly
    (|script_e| <= 1 never clips). ``step`` ignores the action and advances
    nothing (NO ball physics, NO Pong env — PLAN Stage 7); ``pause_tick`` is
    the same §37 no-op hook the real env exposes. ``last_event`` stays
    ``"none"`` so no §37 pause is ever scheduled by the loop.
    """

    def __init__(self, view_span: float):
        self.view_span = float(view_span)
        self.script_e: float = 0.0
        self.done = False
        self.score_a = 0
        self.score_b = 0
        self.hit_count = 0
        self.miss_count = 0
        self.serve_count = 0

    @property
    def state(self) -> PongState:
        return PongState(
            ball_x=0.0,
            ball_y=self.script_e * self.view_span,  # §16 error = script_e
            ball_vx=0.0,
            ball_vy=0.0,
            paddle_a_y=0.0,
            paddle_b_y=0.0,
            score_a=0,
            score_b=0,
            last_event="none",
            rally_hits=0,
        )

    def step(self, left_action: float, right_action: float = 0.0, *, dt: float) -> PongState:
        """No-op step: the scripted target does not respond to the rectangle
        (open-loop diagnostic per PLAN §25); returns the scripted state."""
        return self.state

    def pause_tick(self) -> None:
        """§37 pause hook (never scheduled here; kept for loop parity)."""
        return None


# ---------------------------------------------------------------------------
# Rectangle integration (the ONLY motion code — the Pong paddle clamp verbatim)
# ---------------------------------------------------------------------------


def integrate_rect_y(
    actions: np.ndarray, dt_s: float, pong_cfg: Mapping[str, Any]
) -> np.ndarray:
    """Integrate recorded actions into rectangle y with the Pong paddle clamp.

    Exactly the paddle update of ``PongEnv.step`` (``flypong/pong/env.py``):
    ``clamp_paddle_y(y + paddle_max_speed * clamp(action, -1, 1) * dt, ...)``
    with the frozen ``config/pong.yaml`` constants. The rectangle starts
    centered (y = 0). No new physics.
    """
    actions = np.asarray(actions, dtype=np.float64)
    max_speed = float(pong_cfg["paddle_max_speed_units_per_s"])
    court_y_min, court_y_max = (float(v) for v in pong_cfg["court_y"])
    height = float(pong_cfg["paddle_height"])
    y = 0.0  # starts centered
    out = np.zeros(actions.shape[0], dtype=np.float64)
    for i, action in enumerate(actions.tolist()):
        y = clamp_paddle_y(
            y + max_speed * float(np.clip(action, -1.0, 1.0)) * float(dt_s),
            court_y_min,
            court_y_max,
            height,
        )
        out[i] = y
    return out


# ---------------------------------------------------------------------------
# Offline simulation
# ---------------------------------------------------------------------------


def simulate_rectangle_test(
    *,
    duration_s: float | None = None,
    brain_seed: int | None = None,
    processed_dir: str | Path | None = None,
    blackout_all: bool = False,
    graph: Any = None,
    brain: Any = None,
    retina: Any = None,
    decoder: Any = None,
    env: Any = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run one rectangle-test pass offline and return recording + metadata.

    Per outer 20 ms tick (the §14 order, inside ``loop_common.outer_tick``):
    scripted §16 error -> retinal drive -> 20 ms neural advance -> frozen
    decoder action -> (outside the env) rectangle y via the Pong paddle
    clamp. With ``blackout_all=True`` (the §33 control run) EVERY tick is a
    blank-drive tick: the retina is fed a black image — the no-target steady
    state under the frozen encoder — while brain/decoder still advance.
    Heavy components can be injected (tests with tiny synthetic fixtures);
    any left ``None`` is loaded from the frozen config + processed artifacts.
    """
    pong_cfg = load_yaml("pong")
    params = lc.TickParams.from_config(pong_cfg=pong_cfg, blackout=blackout_all)
    dt_s = params.dt_s
    sched = build_schedule(dt_s, duration_s)
    n = sched["n_ticks"]

    processed = (
        Path(processed_dir) if processed_dir is not None else lc.default_processed_dir()
    )
    if graph is None:
        from flypong.connectome.graph import ConnectomeGraph

        graph = ConnectomeGraph.load(processed)
    if retina is None:
        from flypong.vision.retina import Retina

        retina = Retina(processed / "visual_input_map.parquet")
    if decoder is None:
        from flypong.brain.decoder import SteeringDecoder

        decoder = SteeringDecoder.from_config(processed)
    brain_seed_final = (
        int(brain_seed) if brain_seed is not None else int(pong_cfg["brain_a_seed"])
    )
    if brain is None:
        from flypong.brain.state import BrainState

        brain = BrainState(graph, load_yaml("brain"), seed=brain_seed_final)

    if verbose:
        try:
            lc.print_startup_block(
                version_label="RECTANGLE-TEST" + (" (BLACKOUT CONTROL)" if blackout_all else ""),
                graph=graph,
                brains=(brain,),
                seeds={
                    "game": None,
                    "brain_a": getattr(brain, "seed", brain_seed_final),
                },
                decoder=decoder,
            )
        except Exception as exc:  # noqa: BLE001 — the banner must never stop a run
            print(f"(startup block skipped: {exc})")

    if env is None:
        env = ScriptedTargetEnv(params.view_span)
    flies = (lc.FlyBinding(side="a", brain=brain, retina=retina, decoder=decoder),)

    max_speed = float(pong_cfg["paddle_max_speed_units_per_s"])
    court_y_min, court_y_max = (float(v) for v in pong_cfg["court_y"])
    paddle_height = float(pong_cfg["paddle_height"])

    rec: dict[str, np.ndarray] = {
        "t": np.zeros(n, dtype=np.float64),
        "script_target_x": np.zeros(n, dtype=np.float64),
        "target_x": np.zeros(n, dtype=np.float64),
        "action": np.zeros(n, dtype=np.float64),
        "rect_y": np.zeros(n, dtype=np.float64),
        "rate_left": np.zeros(n, dtype=np.float64),
        "rate_right": np.zeros(n, dtype=np.float64),
        "blank": np.zeros(n, dtype=np.uint8),
        "segment_idx": sched["segment_idx"].astype(np.int16),
    }

    rect_y = 0.0  # rectangle starts centered
    wall_t0 = time.perf_counter()
    for i in range(n):
        e = float(sched["script_target_x"][i])
        env.script_e = e
        # The full §14 tick, identical to the V0/V1 closed loop. On the §33
        # control run (blackout_all) params.blackout makes EVERY tick a
        # blank-drive tick; on the visible run only the schedule's blackout
        # tail passes paused=True.
        tail_blank = bool(sched["blank"][i])
        result = lc.outer_tick(env, flies, params, t=(i + 1) * dt_s, paused=tail_blank)
        fly = result.flies[0]
        action = float(fly.action)  # already ACTION_SIGN-applied + clipped
        # Rectangle motion: the Pong paddle integration verbatim (same clamp,
        # same constants) — driven ONLY by the decoded action.
        rect_y = clamp_paddle_y(
            rect_y + max_speed * float(np.clip(action, -1.0, 1.0)) * dt_s,
            court_y_min,
            court_y_max,
            paddle_height,
        )
        rec["t"][i] = (i + 1) * dt_s
        rec["script_target_x"][i] = e
        rec["target_x"][i] = float(fly.visual_target)  # 0.0 sentinel on blank
        rec["action"][i] = action
        rec["rect_y"][i] = rect_y
        rec["rate_left"][i] = float(fly.rates[0])
        rec["rate_right"][i] = float(fly.rates[1])
        # The EFFECTIVE blank flag (tail pause OR §33 blackout), straight from
        # the loop — this is what makes the two runs' semantics unambiguous.
        rec["blank"][i] = 1 if fly.blank_drive else 0
    wall_s = time.perf_counter() - wall_t0

    # Rectangle velocity from the recorded positions (v[0] = 0: no prior).
    rect_velocity = np.zeros(n, dtype=np.float64)
    if n > 1:
        rect_velocity[1:] = np.diff(rec["rect_y"]) / dt_s
    rec["rect_velocity"] = rect_velocity

    metrics = compute_metrics(
        rec, dt_s=dt_s, segments=sched["segments"], max_speed=max_speed
    )

    summary: dict[str, Any] = {
        "version_label": "RECTANGLE-TEST",
        "plan": "Stage 7 rectangle test (PLAN Stage 7, §25); offline simulation (§13)",
        "run_kind": "blackout_control" if blackout_all else "visible",
        "simulated_duration_s": float(n * dt_s),
        "outer_ticks": int(n),
        "outer_dt_s": float(dt_s),
        "game_hz": float(1.0 / dt_s),
        "duration_scale": float(sched["duration_scale"]),
        "visible_ticks": int(n - int(rec["blank"].sum())),
        "blank_ticks": int(rec["blank"].sum()),
        "seeds": {
            # No game/physics seed exists (no ball); the brain seed drives the
            # documented Poisson background (config/brain.yaml, PLAN §39).
            "brain_seed": brain_seed_final,
            "game_seed": None,
        },
        "schedule_constant": [dict(s) for s in SCHEDULE],
        "segments": sched["segments"],
        "sign_convention": (
            "script e = clip(error/view_span, -1, 1); e > 0 = target RIGHT of the "
            "fly's visual field (§16). SteeringDecoder positive = right population "
            "dominant = steer right. loop_common.ACTION_SIGN = +1 maps positive "
            "action to rectangle velocity toward +y (up). EXPECTED target->velocity "
            "correlation is therefore POSITIVE. §35 mirroring is sign-safe: "
            "render(-e, mirrored=True) == render(e) bitwise, so a mirrored fly "
            "would receive the identical drive. Correlations use script_target_x, "
            "which equals the recorded encoded target on every non-blank tick "
            "(|e| <= 1 never clips); blank ticks carry the 0.0 sentinel."
        ),
        "rectangle_integration": (
            "clamp_paddle_y(y + paddle_max_speed * clamp(action, -1, 1) * dt, ...) "
            "— the PongEnv.step paddle update verbatim; rectangle starts centered."
        ),
        "blackout_control": (
            "The §33 mechanism verbatim: the SAME schedule is simulated twice "
            "(same seeds, fresh brain/retina/decoder state); the control run "
            "sets TickParams(blackout=True) so every tick is a blank-drive tick "
            "(retina fed a black image = no-target steady state). The 2 s tail "
            "inside the visible run is additionally reported as c_tail with the "
            "documented caveat that its correlation is confounded by the "
            "autonomous post-blackout relaxation transient (a blind pipeline "
            "scores |r| ~ 0.99 on it); the paired-run ratio is the control of "
            "record because it is dominated by the long no-target steady state."
        ),
        "done_when_rules": dict(DONE_WHEN),
        "frozen_constants": {
            "action_sign": float(lc.ACTION_SIGN),
            "paddle_max_speed_units_per_s": max_speed,
            "court_y": [court_y_min, court_y_max],
            "paddle_height": paddle_height,
            "view_span": float(params.view_span),
        },
        "decoder_info": lc.build_decoder_info(decoder),
        "config_hashes": _config_hashes(),
        "wall_clock_s": float(wall_s),
        "sim_s_per_wall_s": (float(n * dt_s) / wall_s) if wall_s > 0 else None,
        "mode": "offline simulation + playback of recorded data (no re-simulation)",
    }
    summary["metrics"] = metrics
    return {
        "rec": rec,
        "summary": summary,
        "params": params,
        "components": (graph, brain, retina, decoder),
    }


# ---------------------------------------------------------------------------
# Metrics (pre-registered done-when)
# ---------------------------------------------------------------------------


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    """NaN-safe Pearson r (NaN when either side is constant/too short)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or b.size < 3 or a.size != b.size:
        return float("nan")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    if a.std() <= 0.0 or b.std() <= 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _corr_vs_lag(target: np.ndarray, velocity: np.ndarray, max_lag: int) -> list[float]:
    """r(lag) with the TARGET LEADING the velocity: r(L) = corr(t[:-L], v[L:])."""
    n = min(target.shape[0], velocity.shape[0])
    lags = range(0, min(max_lag, n - 3) + 1)
    return [_pearson(target[: n - L], velocity[L:n]) for L in lags]


def _curve_peak(curve: list[float]) -> tuple[int, float]:
    """(lag, r) of the max-|r| entry; NaN-safe (returns lag 0, NaN if empty)."""
    best_lag, best_r = 0, float("nan")
    for lag, r in enumerate(curve):
        if math.isnan(r):
            continue
        if math.isnan(best_r) or abs(r) > abs(best_r):
            best_lag, best_r = lag, r
    return best_lag, best_r


def compute_metrics(
    rec: Mapping[str, np.ndarray],
    *,
    dt_s: float,
    segments: list[dict[str, Any]],
    max_speed: float,
) -> dict[str, Any]:
    """Compute the pre-registered done-when metrics from one run's recording.

    ``rec`` needs: script_target_x, target_x, action, rect_y, rect_velocity,
    rate_left, rate_right, blank (effective), segment_idx. All statistics are
    computed from recorded data only. On a §33 blackout-control run the (a)
    correlation is the CONTROL value (the scripted target was never visible);
    on the visible run it is the done-when value.
    """
    script = np.asarray(rec["script_target_x"], dtype=np.float64)
    target = np.asarray(rec["target_x"], dtype=np.float64)
    action = np.asarray(rec["action"], dtype=np.float64)
    rect_y = np.asarray(rec["rect_y"], dtype=np.float64)
    velocity = np.asarray(rec["rect_velocity"], dtype=np.float64)
    blank = np.asarray(rec["blank"]) > 0
    n = velocity.shape[0]
    max_lag = max(1, int(round(MAX_LAG_S / dt_s)))

    blank_idx = np.flatnonzero(blank)
    n_visible = int(blank_idx[0]) if blank_idx.size else n  # leading visible span
    fully_blanked = bool(blank.all())

    # (a) correlation over the analysis window: the leading visible span of a
    # normal run, the whole run for a §33 control run (no visible span).
    corr_lo, corr_hi = (0, n) if fully_blanked else (0, max(n_visible, 3))
    curve_rect = _corr_vs_lag(
        script[corr_lo:corr_hi], velocity[corr_lo:corr_hi], max_lag
    )
    curve_cmd = _corr_vs_lag(
        script[corr_lo:corr_hi],
        action[corr_lo:corr_hi] * max_speed,
        max_lag,
    )
    curve_recorded_target = (
        _corr_vs_lag(target[corr_lo:corr_hi], velocity[corr_lo:corr_hi], max_lag)
        if not fully_blanked
        else []
    )
    lag_rect, r_rect = _curve_peak(curve_rect)
    lag_cmd, r_cmd = _curve_peak(curve_cmd)

    # (b) hold-segment means (visible runs only; blank ticks excluded, and the
    # artificial v[0] = 0 boundary is excluded).
    hold_stats: dict[str, Any] = {}
    hold_means: dict[str, list[float]] = {"left": [], "right": []}
    action_means: dict[str, list[float]] = {"left": [], "right": []}
    for i, seg in enumerate(segments):
        if seg["kind"] != "hold":
            continue
        lo, hi = int(seg["tick_start"]), int(seg["tick_stop"])
        tick_range = np.arange(lo, hi)
        tick_range = tick_range[(tick_range >= 1) & ~blank[tick_range]]
        if tick_range.size == 0:
            continue
        side = "left" if float(seg["x"]) < 0 else "right"
        hold_means[side].extend(velocity[tick_range].tolist())
        action_means[side].extend(action[tick_range].tolist())
        # Unique key: two holds share a name in the documented schedule.
        hold_stats[f"{seg['name']}@{seg['t_start']:.1f}-{seg['t_stop']:.1f}s"] = {
            "side": side,
            "ticks": int(tick_range.size),
            "mean_rect_velocity": float(np.mean(velocity[tick_range])),
            "mean_action": float(np.mean(action[tick_range])),
            "mean_rect_y": float(np.mean(rect_y[tick_range])),
            "mean_rate_left": float(np.mean(np.asarray(rec["rate_left"])[tick_range])),
            "mean_rate_right": float(np.mean(np.asarray(rec["rate_right"])[tick_range])),
        }
    mean_v = {k: (float(np.mean(v)) if v else float("nan")) for k, v in hold_means.items()}
    mean_a = {k: (float(np.mean(v)) if v else float("nan")) for k, v in action_means.items()}

    # (c-tail) correlation of the counterfactual script with the rectangle
    # velocity inside the run's own blackout tail (visible runs only; see the
    # module docstring for why this is reported but is NOT the control of
    # record: the autonomous post-blackout relaxation transient correlates
    # with any smooth counterfactual).
    curve_tail: list[float] = []
    if blank_idx.size >= 4 and not fully_blanked:
        b0 = int(blank_idx[0])
        curve_tail = _corr_vs_lag(script[b0:], velocity[b0:], max_lag)
    lag_tail, r_tail = _curve_peak(curve_tail)

    visible_peak_abs = abs(r_rect) if not math.isnan(r_rect) else float("nan")
    tail_peak_abs = abs(r_tail) if not math.isnan(r_tail) else float("nan")

    a_pass = (
        not math.isnan(r_rect)
        and visible_peak_abs >= DONE_WHEN["a_min_abs_corr"]
        and (r_rect > 0) == (DONE_WHEN["a_expected_sign"] > 0)
    )
    b_pass = (
        not math.isnan(mean_v["left"])
        and not math.isnan(mean_v["right"])
        and mean_v["left"] < 0.0 < mean_v["right"]
    )

    return {
        "a_target_vs_rect_velocity": {
            "window": [int(corr_lo), int(corr_hi)],
            "expected_sign": "positive (target right -> action + -> rectangle +y)",
            "best_lag_ms": float(lag_rect * dt_s * 1000.0),
            "r_at_best_lag": r_rect,
            "max_abs_r": visible_peak_abs,
            "curve_per_lag": curve_rect,
            "recorded_target_x_r_at_best_lag": (
                _curve_peak(curve_recorded_target)[1] if curve_recorded_target else float("nan")
            ),
            "commanded_velocity_best_lag_ms": float(lag_cmd * dt_s * 1000.0),
            "commanded_velocity_r_at_best_lag": r_cmd,
            "is_blackout_control_run": fully_blanked,
        },
        "b_hold_means": {
            "left_hold_mean_rect_velocity": mean_v["left"],
            "right_hold_mean_rect_velocity": mean_v["right"],
            "left_hold_mean_action": mean_a["left"],
            "right_hold_mean_action": mean_a["right"],
            "per_segment": hold_stats,
        },
        "c_tail_secondary": {
            "counterfactual": "hold left 0.5 s -> sweep to right 1 s -> hold right 0.5 s",
            "caveat": (
                "confounded by the autonomous post-blackout relaxation transient "
                "(a blind synthetic pipeline scores |r| ~ 0.99 here); reported "
                "for transparency only — the control of record is the §33 "
                "paired blackout run (see c_blackout_control)"
            ),
            "best_lag_ms": float(lag_tail * dt_s * 1000.0) if not math.isnan(r_tail) else None,
            "r_at_best_lag": r_tail,
            "max_abs_r": tail_peak_abs,
            "curve_per_lag": curve_tail,
        },
        "done_when_partial": {
            "a_pass": bool(a_pass),
            "b_pass": bool(b_pass),
        },
    }


def merge_blackout_control(
    visible_metrics: Mapping[str, Any],
    blackout_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Combine the visible run and the §33 paired blackout run into metric (c).

    The control of record: |r| between the (invisible) scripted target and
    rectangle velocity over the WHOLE blackout run vs the visible run's (a)
    value. A constant blackout velocity (undefined correlation) is the
    strongest possible collapse and counts as ratio 0.
    """
    r_vis = float(visible_metrics["a_target_vs_rect_velocity"]["r_at_best_lag"])
    r_blk = float(blackout_metrics["a_target_vs_rect_velocity"]["r_at_best_lag"])
    vis_peak = abs(r_vis) if not math.isnan(r_vis) else float("nan")
    if math.isnan(r_blk):
        blk_peak = 0.0
        collapsed_to_constant = True
    else:
        blk_peak = abs(r_blk)
        collapsed_to_constant = False
    ratio = (blk_peak / vis_peak) if (vis_peak and not math.isnan(vis_peak)) else float("nan")
    c_pass = (not math.isnan(ratio)) and ratio < DONE_WHEN["c_max_ratio_to_visible"]
    return {
        "control_of_record": "§33 paired blackout run (same schedule + seeds, every tick blank-drive)",
        "visible_r_at_best_lag": r_vis,
        "visible_max_abs_r": vis_peak,
        "blackout_r_at_best_lag": r_blk,
        "blackout_max_abs_r": blk_peak,
        "blackout_velocity_constant": collapsed_to_constant,
        "max_abs_r_ratio_to_visible": ratio,
        "c_tail_secondary": dict(visible_metrics.get("c_tail_secondary", {})),
        "pass": bool(c_pass),
    }


def finalize_done_when(metrics: dict[str, Any]) -> dict[str, Any]:
    """Fill in the final done-when block after the blackout control is merged."""
    partial = metrics.get("done_when_partial", {})
    control = metrics.get("c_blackout_control", {})
    metrics["done_when"] = {
        "rules": dict(DONE_WHEN),
        "a_pass": bool(partial.get("a_pass", False)),
        "b_pass": bool(partial.get("b_pass", False)),
        "c_pass": bool(control.get("pass", False)),
        "passed": bool(
            partial.get("a_pass", False)
            and partial.get("b_pass", False)
            and control.get("pass", False)
        ),
    }
    return metrics


# ---------------------------------------------------------------------------
# Run directory I/O
# ---------------------------------------------------------------------------

_CONFIG_HASH_FILES = (
    "config/vision.yaml",
    "config/decoder.yaml",
    "config/pong.yaml",
    "config/brain.yaml",
    "config/graph.yaml",
    "data/processed/decoder_neurons.json",
    "data/processed/visual_input_map.parquet",
    "data/processed/graph_manifest.json",
)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _config_hashes() -> dict[str, str | None]:
    return {rel: _sha256(repo_root() / rel) for rel in _CONFIG_HASH_FILES}


def default_run_dir() -> Path:
    """``runs/rectangle_<YYYYMMDD_HHMMSS>`` under the repo."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return repo_root() / "runs" / f"rectangle_{stamp}"


_TICK_FIELDS = (
    "t",
    "script_target_x",
    "target_x",
    "action",
    "rect_y",
    "rect_velocity",
    "rate_left",
    "rate_right",
    "blank",
    "segment_idx",
)


def save_run(
    run_dir: str | Path,
    rec: Mapping[str, np.ndarray],
    summary: Mapping[str, Any],
    rec_control: Mapping[str, np.ndarray] | None = None,
) -> Path:
    """Write ``summary.json`` + ``ticks.npz`` (+ ``ticks_blackout_control.npz``)
    into ``run_dir`` and return it."""
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    fields = {k: np.asarray(rec[k]) for k in _TICK_FIELDS if k in rec}
    np.savez_compressed(out / "ticks.npz", **fields)
    if rec_control is not None:
        ctrl = {k: np.asarray(rec_control[k]) for k in _TICK_FIELDS if k in rec_control}
        np.savez_compressed(out / "ticks_blackout_control.npz", **ctrl)
    with (out / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(dict(summary), fh, indent=2, default=_json_default)
        fh.write("\n")
    return out


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj)!r}")


def load_run(
    run_dir: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, np.ndarray] | None]:
    """Load a saved rectangle run directory (recorded data only).

    Returns ``(rec, summary, rec_control)``; ``rec_control`` is the §33
    blackout-control run's ticks when the run dir carries one, else ``None``.
    """
    d = Path(run_dir)
    with (d / "summary.json").open("r", encoding="utf-8") as fh:
        summary = json.load(fh)
    with np.load(d / "ticks.npz") as data:
        rec = {k: np.asarray(data[k]) for k in data.files}
    rec_control: dict[str, np.ndarray] | None = None
    ctrl_path = d / "ticks_blackout_control.npz"
    if ctrl_path.is_file():
        with np.load(ctrl_path) as data:
            rec_control = {k: np.asarray(data[k]) for k in data.files}
    for arrays in (rec, rec_control):
        if arrays is not None and "rect_velocity" not in arrays and "rect_y" in arrays:
            # Derived from recorded positions only (arithmetic, not re-sim).
            dt_s = float(summary.get("outer_dt_s", 0.02))
            v = np.zeros_like(arrays["rect_y"], dtype=np.float64)
            if v.shape[0] > 1:
                v[1:] = np.diff(arrays["rect_y"]) / dt_s
            arrays["rect_velocity"] = v
    return rec, summary, rec_control


# ---------------------------------------------------------------------------
# Pygame scene: the minimal Stage 7 window (recorded data only)
# ---------------------------------------------------------------------------

_WINDOW_SIZE = (960, 620)
_TRACK_COLOR = (70, 70, 70)
_BG_COLOR = (24, 24, 28)
_TARGET_COLOR = (235, 235, 235)
_RECT_COLOR = (240, 200, 60)
_TEXT_COLOR = (200, 200, 200)
_ACCENT_COLOR = (120, 180, 255)


class RectangleScene:
    """Minimal Stage 7 display: target track (top) + rectangle track (middle).

    Renders ONLY recorded tick data (PLAN §13/§45: a replay of the genuine
    simulation, never a re-simulation). Layout mirrors the §25 diagram:
    VISUAL TARGET (horizontal, e in [-1, 1]) -> [fly visual input -> connectome
    -> decoder, shown as HUD numbers] -> ONE RECTANGLE (vertical, up = +y).
    """

    def __init__(self, size: tuple[int, int] = _WINDOW_SIZE):
        self.size = tuple(size)

    # -- geometry helpers ---------------------------------------------------

    def _target_x_px(self, e: float) -> float:
        margin = 80.0
        w = self.size[0]
        return margin + (float(np.clip(e, -1.0, 1.0)) + 1.0) / 2.0 * (w - 2 * margin)

    def _court_geometry(self) -> tuple[float, float, float]:
        """(top_y, bottom_y, px_per_court_unit) of the vertical track."""
        top, bottom = 150.0, self.size[1] - 110.0
        return top, bottom, (bottom - top) / 1.5  # court y in [-0.75, 0.75]

    def _rect_y_px(self, rect_y: float) -> float:
        top, bottom, scale = self._court_geometry()
        return bottom - (float(rect_y) + 0.75) * scale  # up = +y

    # -- drawing ------------------------------------------------------------

    def draw(
        self,
        surface: Any,
        rec: Mapping[str, np.ndarray],
        index: int,
        summary: Mapping[str, Any],
    ) -> None:
        import pygame  # lazy: keeps the sim/metrics importable without pygame

        i = int(index)
        n = int(np.asarray(rec["t"]).shape[0])
        i = max(0, min(n - 1, i))
        blank = bool(np.asarray(rec["blank"])[i] > 0)
        e = float(np.asarray(rec["script_target_x"])[i])
        encoded = float(np.asarray(rec["target_x"])[i])
        rect_y = float(np.asarray(rec["rect_y"])[i])
        action = float(np.asarray(rec["action"])[i])
        rl = float(np.asarray(rec["rate_left"])[i])
        rr = float(np.asarray(rec["rate_right"])[i])
        t = float(np.asarray(rec["t"])[i])
        seg_i = int(np.asarray(rec["segment_idx"])[i])
        segs = summary.get("segments") or []
        seg = segs[seg_i] if seg_i < len(segs) else {}
        seg_name = str(seg.get("name", "?"))

        surface.fill(_BG_COLOR)
        pygame.font.init()
        small = pygame.font.Font(None, 22)
        big = pygame.font.Font(None, 30)

        def text(txt, x, y, color=_TEXT_COLOR, font=small, center=False):
            img = font.render(txt, True, color)
            r = img.get_rect()
            if center:
                r.center = (int(x), int(y))
            else:
                r.left, r.centery = int(x), int(y)
            surface.blit(img, r)

        # -- target track (the fly's visual field, horizontal) --------------
        track_y = 90.0
        text("VISUAL TARGET — normalized error e (dark_on_background encoder)", 80, 48, color=_ACCENT_COLOR, font=big)
        pygame.draw.line(surface, _TRACK_COLOR, (80, track_y), (self.size[0] - 80, track_y), 3)
        for ex, label in ((-1.0, "far left (e=-1)"), (0.0, "center (e=0)"), (1.0, "far right (e=+1)")):
            x = self._target_x_px(ex)
            pygame.draw.line(surface, _TRACK_COLOR, (x, track_y - 8), (x, track_y + 8), 2)
            text(label, x, track_y + 24, center=True)
        if blank:
            text(
                "BLACKOUT — target invisible (blank drive: §33/§37 no-target steady state)",
                self.size[0] / 2, track_y - 24, color=(255, 120, 120), center=True,
            )
        else:
            x = self._target_x_px(e)
            pygame.draw.circle(surface, (18, 18, 18), (int(x), int(track_y)), 12)
            pygame.draw.circle(surface, _TARGET_COLOR, (int(x), int(track_y)), 12, 2)
            text(
                f"script e = {e:+.2f}   encoded = {encoded:+.2f}",
                max(180.0, min(x, self.size[0] - 180.0)), track_y - 24, center=True,
            )

        # -- rectangle track (paddle court, vertical; up = +y) ---------------
        top, bottom, scale = self._court_geometry()
        cx = self.size[0] / 2
        text("RECTANGLE — driven ONLY by the decoder action (up = +y)", cx, 138, color=_ACCENT_COLOR, center=True, font=big)
        pygame.draw.line(surface, _TRACK_COLOR, (cx, top), (cx, bottom), 2)
        for cy, label in ((0.75, "+0.75 top wall"), (0.0, "center"), (-0.75, "-0.75 bottom wall")):
            y = bottom - (cy + 0.75) * scale
            pygame.draw.line(surface, _TRACK_COLOR, (cx - 14, y), (cx + 14, y), 2)
            text(label, cx + 24, y)
        rect_h = 0.28 * scale  # frozen paddle_height
        pygame.draw.rect(
            surface,
            _RECT_COLOR,
            pygame.Rect(
                int(cx - 20),
                int(self._rect_y_px(rect_y) - rect_h / 2),
                40,
                int(max(4, rect_h)),
            ),
        )

        # -- HUD --------------------------------------------------------------
        hud = (
            f"t = {t:6.2f} s   tick {i + 1}/{n}   segment: {seg_name}   "
            f"action = {action:+.3f}   rates L/R = {rl:6.2f}/{rr:6.2f} Hz"
        )
        text(hud, 40, self.size[1] - 52)
        text(
            "offline replay of RECORDED data (PLAN §13/§45) — rectangle moves only via retina -> brain -> decoder",
            40,
            self.size[1] - 24,
        )

    # -- headless frame dump -------------------------------------------------

    def dump_frames(
        self,
        rec: Mapping[str, np.ndarray],
        indices: list[int],
        summary: Mapping[str, Any],
        out_dir: str | Path,
        name_for: Callable[[int], str] = lambda i: f"{i:04d}",
    ) -> list[Path]:
        """Render the selected RECORDED ticks as PNGs (SDL dummy driver)."""
        import pygame  # lazy import

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.font.init()
        pygame.display.init()
        surface = pygame.display.set_mode(self.size)  # dummy driver: no window
        paths: list[Path] = []
        for i in indices:
            self.draw(surface, rec, int(i), summary)
            path = out / f"frame_{name_for(int(i))}.png"
            pygame.image.save(surface, str(path))
            if not path.is_file():  # pragma: no cover — pygame raises on failure
                raise RuntimeError(f"frame not written: {path}")
            paths.append(path)
        pygame.display.quit()
        return paths

    # -- interactive playback -------------------------------------------------

    def play(
        self,
        rec: Mapping[str, np.ndarray],
        summary: Mapping[str, Any],
        *,
        fps: float | None = None,
    ) -> None:
        """Interactive playback of the recorded ticks (never re-simulates).

        Controls: SPACE pause/resume, LEFT/RIGHT step one tick,
        UP/DOWN playback speed, ESC quit.
        """
        import pygame  # lazy import

        rate = float(fps) if fps else float(summary.get("game_hz", 50.0))
        n = int(np.asarray(rec["t"]).shape[0])
        pygame.init()
        surface = pygame.display.set_mode(self.size)
        pygame.display.set_caption("flypong — Stage 7 rectangle test (recorded data)")
        clock = pygame.time.Clock()
        index, speed, paused = 0, 1.0, False
        running = True
        while running and index < n:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_LEFT:
                        index = max(0, index - 1)
                    elif event.key == pygame.K_RIGHT:
                        index = min(n - 1, index + 1)
                    elif event.key == pygame.K_UP:
                        speed = min(8.0, speed * 1.25)
                    elif event.key == pygame.K_DOWN:
                        speed = max(0.25, speed / 1.25)
            if not paused:
                index += 1
                if index >= n:
                    index = n - 1
            self.draw(surface, rec, index, summary)
            pygame.display.flip()
            clock.tick(rate * speed)
        pygame.quit()


def representative_frames(summary: Mapping[str, Any]) -> list[int]:
    """One mid-segment tick per schedule segment (visual evidence frames)."""
    ticks: list[int] = []
    for seg in summary.get("segments", []):
        lo, hi = int(seg["tick_start"]), int(seg["tick_stop"])
        if hi > lo:
            ticks.append((lo + hi) // 2)
    return ticks


# ---------------------------------------------------------------------------
# Metrics report (stdout)
# ---------------------------------------------------------------------------


def print_metrics(summary: Mapping[str, Any], print_fn: Callable[..., None] = print) -> None:
    m = summary.get("metrics", {})
    a = m.get("a_target_vs_rect_velocity", {})
    b = m.get("b_hold_means", {})
    c = m.get("c_blackout_control", {})
    tail = m.get("c_tail_secondary", c.get("c_tail_secondary", {}))
    d = m.get("done_when", {})
    print_fn("")
    print_fn("Stage 7 rectangle test — done-when metrics")
    print_fn("-------------------------------------------")
    print_fn(
        f"(a) target x vs rectangle velocity: r = {a.get('r_at_best_lag', float('nan')):+.3f} "
        f"at lag {a.get('best_lag_ms', float('nan')):.0f} ms "
        f"(expected sign: {a.get('expected_sign', '?')}; max|r| = {a.get('max_abs_r', float('nan')):.3f})"
    )
    print_fn(
        f"    commanded velocity (pre-clamp): r = {a.get('commanded_velocity_r_at_best_lag', float('nan')):+.3f} "
        f"at lag {a.get('commanded_velocity_best_lag_ms', float('nan')):.0f} ms"
    )
    lv = b.get("left_hold_mean_rect_velocity", float("nan"))
    rv = b.get("right_hold_mean_rect_velocity", float("nan"))
    print_fn(
        f"(b) mean rect velocity: left-hold {lv:+.4f} u/s vs right-hold {rv:+.4f} u/s "
        f"(opposite signs required: {'YES' if (lv < 0 < rv) else 'NO'})"
    )
    la = b.get("left_hold_mean_action", float("nan"))
    ra = b.get("right_hold_mean_action", float("nan"))
    print_fn(f"    mean action: left-hold {la:+.3f} vs right-hold {ra:+.3f}")
    if c:
        br = c.get("blackout_r_at_best_lag", float("nan"))
        print_fn(
            f"(c) §33 blackout control run: r = {br:+.3f} "
            f"(max|r| {c.get('blackout_max_abs_r', float('nan')):.3f} vs visible "
            f"{c.get('visible_max_abs_r', float('nan')):.3f}; ratio "
            f"{c.get('max_abs_r_ratio_to_visible', float('nan')):.2f} must be < "
            f"{DONE_WHEN['c_max_ratio_to_visible']})"
        )
    if tail:
        print_fn(
            f"    2 s tail (secondary, drift-confounded): r = {tail.get('r_at_best_lag', float('nan')):+.3f}"
        )
    print_fn(
        f"DONE-WHEN: a={d.get('a_pass')} b={d.get('b_pass')} c={d.get('c_pass')} "
        f"-> {'PASSED' if d.get('passed') else 'NOT PASSED'}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rectangle_test.py",
        description=(
            "Stage 7 rectangle test: scripted visual target -> fly visual pathway -> "
            "frozen decoder -> one rectangle (offline sim + playback of recorded data)."
        ),
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        default=None,
        help="existing run directory to load (playback/report from recorded data; no simulation)",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=None,
        help=f"simulated seconds; SCALES the documented {TOTAL_SCHEDULE_S:g} s schedule "
        "(default: the full documented schedule)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="brain seed (Poisson background, PLAN §39); default: config brain_a_seed",
    )
    parser.add_argument(
        "--record-dir",
        nargs="?",
        const="AUTO",
        default=None,
        help="write a run directory (summary.json + ticks.npz + frames/); "
        "default location when the flag is passed bare: runs/rectangle_<ts>",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="open the playback window on the recorded data (a saved run dir, "
        "or the fresh simulation when no run dir is given)",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=None,
        help="processed-data directory (defaults to <repo>/data/processed)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="playback frames per second (default: the recorded game rate, 50)",
    )
    parser.add_argument(
        "--no-frames",
        action="store_true",
        help="skip writing the evidence PNG frames when --record-dir",
    )
    parser.add_argument(
        "--skip-control-run",
        action="store_true",
        help="skip the §33 paired blackout control run (metrics a/b only; c not evaluable)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.run_dir is not None:
        # Playback/report from a SAVED run directory — recorded data only.
        run_dir = Path(args.run_dir)
        if not run_dir.is_dir():
            print(f"rectangle_test: run directory not found: {run_dir}", file=sys.stderr)
            return 2
        rec, summary, _ = load_run(run_dir)
        print(f"loaded run: {run_dir}")
        print_metrics(summary)
        if args.play:
            try:
                RectangleScene().play(rec, summary, fps=args.fps)
            except Exception as exc:  # pygame.error and friends when headless
                print(f"rectangle_test: could not open a display window ({exc}).", file=sys.stderr)
                return 3
        return 0

    # Fresh offline simulation: visible run, then the §33 paired blackout run.
    visible = simulate_rectangle_test(
        duration_s=args.duration_s,
        brain_seed=args.seed,
        processed_dir=args.processed_dir,
        verbose=True,
    )
    rec, summary = visible["rec"], visible["summary"]

    rec_control = None
    if not args.skip_control_run:
        print("\n--- §33 blackout control run (same schedule + seeds, all ticks blank) ---")
        control = simulate_rectangle_test(
            duration_s=args.duration_s,
            brain_seed=args.seed,
            processed_dir=args.processed_dir,
            blackout_all=True,
            graph=visible["components"][0],  # immutable graph: shared by design
            verbose=False,
        )
        # Free the control run's dynamic components before merging/saving.
        del control["components"]
        rec_control = control["rec"]
        summary["metrics"]["c_blackout_control"] = merge_blackout_control(
            summary["metrics"], control["summary"]["metrics"]
        )
    summary["metrics"] = finalize_done_when(summary["metrics"])
    print_metrics(summary)

    if args.record_dir is not None:
        out = default_run_dir() if args.record_dir == "AUTO" else Path(args.record_dir)
        save_run(out, rec, summary, rec_control=rec_control)
        frame_paths: list[Path] = []
        if not args.no_frames:
            try:
                frame_paths = RectangleScene().dump_frames(
                    rec,
                    representative_frames(summary),
                    summary,
                    out / "frames",
                    name_for=lambda i: f"{i:04d}",
                )
            except Exception as exc:  # noqa: BLE001 — frames are evidence, not the run
                print(f"rectangle_test: frame rendering failed ({exc})", file=sys.stderr)
        summary["run_dir"] = str(out)
        summary["frame_files"] = [p.name for p in frame_paths]
        with (Path(out) / "summary.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, default=_json_default)
            fh.write("\n")
        print(f"run dir: {out.resolve()}")
        for p in frame_paths:
            print(f"  frame: {p.name}")

    if args.play:
        try:
            RectangleScene().play(rec, summary, fps=args.fps)
        except Exception as exc:  # pygame.error and friends when headless
            print(f"rectangle_test: could not open a display window ({exc}).", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
