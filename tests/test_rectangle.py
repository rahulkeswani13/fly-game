"""Stage 7 rectangle test (scripts/rectangle_test.py; PLAN Stage 7, §25).

Tiny-graph variants of the closed-loop fakes (tests/test_closed_loop.py
pattern) drive a SHORT scaled schedule so the whole module stays fast:

* The script runs end to end and records the documented per-tick trajectory
  (script target, encoded target, action, rectangle y/velocity, rates,
  effective blank flag).
* The recorded encoded target equals the scripted error on every non-blank
  tick (and the 0.0 sentinel on blank ticks) — the §16 boundary holds.
* Rectangle y integrates the recorded actions with EXACTLY the Pong paddle
  clamp (``clamp_paddle_y`` + ``paddle_max_speed``), starting centered, and
  saturates at the court wall.
* The §33 blackout control exists: the paired all-blank run records no
  target and no target-driven motion, the control metric is merged, and the
  pre-registered done-when evaluation passes for the responsive pipeline.
* A saved run directory round-trips and dumps deterministic headless PNG
  frames from the recorded data only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from flypong.brain.decoder import SteeringDecoder
from flypong.connectome.graph import ConnectomeGraph
from flypong.config import load_yaml
from flypong.pong.physics import clamp_paddle_y
from scripts.rectangle_test import (
    DONE_WHEN,
    SCHEDULE,
    TOTAL_SCHEDULE_S,
    RectangleScene,
    build_schedule,
    compute_metrics,
    finalize_done_when,
    integrate_rect_y,
    load_run,
    merge_blackout_control,
    representative_frames,
    save_run,
    simulate_rectangle_test,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PONG_CFG = load_yaml("pong")
RENDER_SKIP = pytest.mark.skipif(
    __import__("importlib.util", fromlist=["util"]).find_spec("pygame") is None,
    reason="pygame not installed",
)


# ----------------------------------------------------------------------------
# Tiny fixtures (conftest/test_closed_loop tiny-graph pattern)
# ----------------------------------------------------------------------------


def tiny_graph(n: int = 12) -> ConnectomeGraph:
    """12 neurons; 0 -> 1..5 and 6 -> 7..11 (w=100), plus 1 -> 2 (w=10)."""
    src = np.array([0] * 5 + [6] * 5 + [1], dtype=np.int64)
    dst = np.array([1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 2], dtype=np.int64)
    wts = np.array([100.0] * 10 + [10.0], dtype=np.float32)
    order = np.argsort(src, kind="stable")
    counts = np.bincount(src[order], minlength=n)
    row_ptr = np.zeros(n + 1, dtype=np.uint64)
    row_ptr[1:] = np.cumsum(counts)
    return ConnectomeGraph(
        row_ptr=row_ptr,
        dest=dst[order].astype(np.uint32),
        weight=wts[order],
        body_ids=np.arange(n, dtype=np.uint64) * 10,
    )


class SignedRetina:
    """Duck-typed Retina mapping the scripted error's SIGN to one side.

    ``e > 0`` drives node 1 (the decoder's right population), ``e < -0.05``
    drives node 0 (left); blank/black images produce zero drive. This makes
    the tiny pipeline's action follow the scripted target's sign, which is
    all the rectangle test needs to exercise its machinery end to end.
    """

    def __init__(self) -> None:
        self.node_indices = np.array([0, 1], dtype=np.uint32)
        self.calls: list = []

    def encode(self, stimulus, mirrored: bool = False, dt_ms: float = 20.0):
        self.calls.append(stimulus)
        if isinstance(stimulus, np.ndarray) and stimulus.ndim == 2:
            return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.float32)
        e = float(stimulus)
        if e > 0.05:
            return np.array([1], dtype=np.uint32), np.array([5.0], dtype=np.float32)
        if e < -0.05:
            return np.array([0], dtype=np.uint32), np.array([5.0], dtype=np.float32)
        return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.float32)


class DriveBrain:
    """Duck-typed BrainState: driven nodes spike proportionally to drive."""

    def __init__(self, n: int = 12) -> None:
        self.n = n
        self.t_ms = 0.0

    def advance(self, duration_ms: float, external_drive=None) -> np.ndarray:
        counts = np.zeros(self.n, dtype=np.int32)
        if external_drive is not None:
            indices, values = external_drive
            for i, v in zip(indices, values):
                counts[int(i)] = int(round(float(v)))
        self.t_ms += float(duration_ms)
        return counts


def fresh_components():
    """A fresh (brain, retina, decoder) triple — components hold state and
    must never be shared across runs."""
    brain = DriveBrain()
    retina = SignedRetina()
    decoder = SteeringDecoder(
        left_indices=[0],
        right_indices=[1],
        center_bias=0.0,
        response_scale=5.0,
        smoothing_tau_ms=150.0,
        n_neurons=12,
    )
    return brain, retina, decoder


def run_pair(duration_s: float = 1.4):
    """Visible run + §33 paired blackout control on the tiny pipeline."""
    graph = tiny_graph()
    brain, retina, decoder = fresh_components()
    visible = simulate_rectangle_test(
        duration_s=duration_s,
        graph=graph,
        brain=brain,
        retina=retina,
        decoder=decoder,
        verbose=False,
    )
    cbrain, cretina, cdecoder = fresh_components()
    control = simulate_rectangle_test(
        duration_s=duration_s,
        graph=graph,
        brain=cbrain,
        retina=cretina,
        decoder=cdecoder,
        blackout_all=True,
        verbose=False,
    )
    visible["summary"]["metrics"]["c_blackout_control"] = merge_blackout_control(
        visible["summary"]["metrics"], control["summary"]["metrics"]
    )
    finalize_done_when(visible["summary"]["metrics"])
    return visible, control


# ----------------------------------------------------------------------------
# Schedule constants
# ----------------------------------------------------------------------------


def test_schedule_is_the_documented_constant():
    """The trajectory schedule is a documented module constant: 12 s visible
    (hold L / sweep / hold R / sweep / hold L) + 2 s blackout control tail."""
    names = [s["name"] for s in SCHEDULE]
    assert names == [
        "hold_left",
        "sweep_left_to_right",
        "hold_right",
        "sweep_right_to_left",
        "hold_left",
        "blackout_hold_left",
        "blackout_sweep_left_to_right",
        "blackout_hold_right",
    ]
    assert TOTAL_SCHEDULE_S == pytest.approx(14.0)
    assert [float(s["duration_s"]) for s in SCHEDULE] == [3.0, 2.0, 3.0, 2.0, 2.0, 0.5, 1.0, 0.5]
    assert [bool(s.get("blackout", False)) for s in SCHEDULE] == [
        False, False, False, False, False, True, True, True,
    ]
    sched = build_schedule(0.02)
    assert sched["n_ticks"] == 700
    # Holds sit at the extremes; sweeps connect them; the tail is blanked.
    assert sched["script_target_x"][0] == -1.0
    assert sched["script_target_x"][100] == -1.0  # mid first left hold
    assert sched["script_target_x"][325] == 1.0  # mid right hold (250..400)
    assert sched["script_target_x"][550] == -1.0  # mid second left hold
    assert sched["blank"][:600].sum() == 0
    assert sched["blank"][600:].all()


# ----------------------------------------------------------------------------
# Rectangle integration = the Pong paddle clamp
# ----------------------------------------------------------------------------


def test_integrate_rect_y_uses_the_paddle_clamp():
    """Rectangle starts centered and integrates actions with exactly the
    PongEnv paddle update (clamp_paddle_y + paddle_max_speed), saturating at
    the court wall."""
    actions = np.ones(100)  # 100 ticks of full-up command
    y = integrate_rect_y(actions, 0.02, PONG_CFG)
    assert y[0] == pytest.approx(0.9 * 0.02)  # one tick from center
    wall = PONG_CFG["court_y"][1] - PONG_CFG["paddle_height"] / 2.0
    assert y[-1] == pytest.approx(wall)  # clamped at the top wall
    back = integrate_rect_y(np.concatenate([np.ones(50), -np.ones(100)]), 0.02, PONG_CFG)
    assert back[-1] == pytest.approx(-wall)
    # Zero action never moves it.
    assert np.all(integrate_rect_y(np.zeros(10), 0.02, PONG_CFG) == 0.0)
    # Equivalent to composing clamp_paddle_y by hand for a mixed sequence.
    rng_actions = np.array([0.5, -1.0, 1.0, 0.0, 0.3, -0.7] * 10)
    y_manual = 0.0
    for i, a in enumerate(rng_actions):
        y_manual = clamp_paddle_y(
            y_manual + PONG_CFG["paddle_max_speed_units_per_s"] * float(np.clip(a, -1, 1)) * 0.02,
            PONG_CFG["court_y"][0],
            PONG_CFG["court_y"][1],
            PONG_CFG["paddle_height"],
        )
        assert integrate_rect_y(rng_actions[: i + 1], 0.02, PONG_CFG)[-1] == pytest.approx(y_manual)


# ----------------------------------------------------------------------------
# The script runs and records the trajectory
# ----------------------------------------------------------------------------


def test_rectangle_test_records_trajectory_and_done_when():
    """The tiny pipeline runs end to end: the trajectory is recorded with the
    documented fields, the §16 boundary holds (encoded target == script on
    visible ticks, 0.0 sentinel on blank), the rectangle integrates the
    recorded actions with the paddle clamp, and the pre-registered done-when
    metrics pass."""
    visible, control = run_pair(duration_s=1.4)
    rec = visible["rec"]
    summary = visible["summary"]

    assert summary["outer_ticks"] == 70
    for field in (
        "t", "script_target_x", "target_x", "action", "rect_y",
        "rect_velocity", "rate_left", "rate_right", "blank", "segment_idx",
    ):
        assert field in rec
    assert rec["rect_y"][0] != 0.0 or rec["action"][0] != 0.0  # recording is live
    assert np.allclose(rec["t"], (np.arange(70) + 1) * 0.02)

    # §16 boundary: encoded target equals the script on visible ticks.
    nb = rec["blank"] == 0
    assert np.allclose(rec["target_x"][nb], rec["script_target_x"][nb], atol=1e-12)
    assert np.all(rec["target_x"][~nb] == 0.0)

    # Rectangle motion: paddle-clamp integration of the recorded actions only.
    expected_y = integrate_rect_y(rec["action"], 0.02, PONG_CFG)
    assert np.allclose(rec["rect_y"], expected_y, atol=1e-12)
    wall = PONG_CFG["court_y"][1] - PONG_CFG["paddle_height"] / 2.0
    assert np.all(np.abs(rec["rect_y"]) <= wall + 1e-12)

    # Done-when machinery end to end on the responsive tiny pipeline.
    metrics = summary["metrics"]
    assert metrics["done_when"]["a_pass"] is True
    assert metrics["done_when"]["b_pass"] is True
    assert metrics["done_when"]["c_pass"] is True
    assert metrics["done_when"]["passed"] is True
    a = metrics["a_target_vs_rect_velocity"]
    assert a["r_at_best_lag"] > DONE_WHEN["a_min_abs_corr"]  # documented + sign
    b = metrics["b_hold_means"]
    assert b["left_hold_mean_rect_velocity"] < 0 < b["right_hold_mean_rect_velocity"]


def test_blackout_control_run_exists_and_collapses():
    """The §33 paired blackout control: every tick blank, no target encoded,
    no target-driven motion, and the control metric (c) is present and
    collapses relative to the visible run."""
    visible, control = run_pair(duration_s=1.4)
    crec = control["rec"]
    assert np.all(crec["blank"] == 1)  # §33: every tick a blank-drive tick
    assert np.all(crec["target_x"] == 0.0)  # 0.0 sentinel everywhere
    assert np.all(crec["action"] == 0.0)  # the blind pipeline never moves
    assert np.all(crec["rect_y"] == 0.0)  # rectangle stays centered

    metrics = visible["summary"]["metrics"]
    c = metrics["c_blackout_control"]
    assert c["visible_max_abs_r"] > 0.5
    assert c["max_abs_r_ratio_to_visible"] < DONE_WHEN["c_max_ratio_to_visible"]
    assert c["pass"] is True
    # The secondary tail metric is reported with its documented caveat.
    assert "caveat" in metrics["c_tail_secondary"]


def test_metrics_reject_a_target_blind_visible_run():
    """Honesty check: a visible run whose rectangle CANNOT follow the target
    (constant zero decoder output) must fail done-when (a)/(b), never pass
    vacuously. (Correlation is scale-invariant, so a merely SMALL but
    proportional action would still legitimately pass; a constant output is
    the true blind case.)"""

    class ConstantDecoder:
        """Duck-typed decoder returning a constant action (never follows)."""

        def __init__(self, value: float) -> None:
            self.value = float(value)

        def update(self, spike_counts, dt) -> float:
            return self.value

    graph = tiny_graph()
    brain, retina, _ = fresh_components()
    result = simulate_rectangle_test(
        duration_s=0.84, graph=graph, brain=brain, retina=retina,
        decoder=ConstantDecoder(0.0), verbose=False,
    )
    metrics = result["summary"]["metrics"]
    assert metrics["done_when_partial"]["a_pass"] is False
    assert metrics["done_when_partial"]["b_pass"] is False


# ----------------------------------------------------------------------------
# Run directory + playback (recorded data only)
# ----------------------------------------------------------------------------


@RENDER_SKIP
def test_saved_run_roundtrip_and_headless_frames(tmp_path):
    """save_run/load_run round-trip the recorded data; the scene dumps
    deterministic PNG evidence frames from the recorded ticks only."""
    visible, control = run_pair(duration_s=1.4)
    out = save_run(tmp_path / "rect", visible["rec"], visible["summary"],
                   rec_control=control["rec"])
    assert (out / "summary.json").is_file()
    assert (out / "ticks.npz").is_file()
    assert (out / "ticks_blackout_control.npz").is_file()

    rec, summary, ctrl = load_run(out)
    assert np.array_equal(rec["rect_y"], visible["rec"]["rect_y"])
    assert np.array_equal(rec["action"], visible["rec"]["action"])
    assert ctrl is not None and np.array_equal(ctrl["action"], control["rec"]["action"])

    ticks = representative_frames(summary)
    assert len(ticks) == len(SCHEDULE)
    paths = RectangleScene().dump_frames(rec, ticks, summary, out / "frames")
    assert len(paths) == len(ticks)
    for p in paths:
        assert p.is_file() and p.stat().st_size > 1000
    # Deterministic: re-dumping the same recorded tick yields identical bytes.
    again = RectangleScene().dump_frames(rec, ticks[:1], summary, out / "frames2")
    assert paths[0].read_bytes() == again[0].read_bytes()
