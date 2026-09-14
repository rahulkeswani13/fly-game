"""Closed-loop runtime tests for V0/V1 (Stage 8/9/12).

Covers, per PLAN and the Stage 8/12 task:

* V0 plumbing: a scripted brain stub + a real one-neuron-left/right
  :class:`SteeringDecoder` drive the paddle with the sign the spikes imply
  (§32.3/§32.4 at the plumbing level); actions are clipped to [-1, 1].
* Recorder integration: a recorded run directory contains every §47 field,
  the paused/blank extra columns, bounded sampled-activity sets, and the §31
  summary counters (§47).
* Determinism (§48): two identical runs produce bit-identical recorded ticks.
* Blackout (§33): a blackout run blanks the visual drive (extra column +
  zero recorded targets + no spikes) while the loop still runs.
* §37 pause: after a miss the loop runs exactly ``pause_ticks`` blank-drive
  pause ticks, calls ``env.pause_tick()`` each time, holds the ball frozen,
  and never resets the brain.
* V1: both brains share ONE graph object and the graph arrays are never
  mutated (§34, §56.3); state independence under divergent drive (§56.4
  plumbing); Fly B's recorded visual target equals the negated normalized
  A-style error and its retina is called with the §16/§35 mirrored pairing
  (§56.6 at runtime level); the match ends at ``target_score``; brains are
  never reset between points (§37 — verified via monotone ``t_ms``, which a
  reset would zero, plus a reset-call spy).
* No hidden controller (§32.6, §56.9): an AST test keeps every game-geometry
  read inside ``loop_common.raw_egocentric_error``, and a spy decoder proves
  ``update`` is only ever called with ``(spike_counts, dt_ms)``.
* Slow real-graph integration (skipped without ``data/processed``): real
  graph + retina + kernel, determinism, and a drive-level blackout contrast.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from flypong.brain.decoder import SteeringDecoder
from flypong.brain.state import BrainState
from flypong.config import load_yaml, repo_root
from flypong.connectome.graph import ConnectomeGraph
from flypong.pong.env import PongV0, PongV1
from flypong.runtime import loop_common as lc
from flypong.runtime import v0 as v0_module
from flypong.runtime import v1 as v1_module
from flypong.runtime.recorder import TICK_FIELDS, RunRecorder
from flypong.runtime.v0 import run_v0
from flypong.runtime.v1 import run_v1

DATA_PROCESSED = repo_root() / "data" / "processed"


# ----------------------------------------------------------------------------
# Synthetic fixtures (no data/processed needed)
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


class FakeRetina:
    """Duck-typed Retina.

    Scalar (normalized-error) stimuli produce a fixed nonzero drive on
    ``node_indices``; image (blank/blackout) stimuli produce zero drive.
    Every call is recorded as ``(stimulus, mirrored, dt_ms)``.
    """

    def __init__(self, node_indices=(0, 1), value: float = 100.0):
        self.node_indices = np.asarray(node_indices, dtype=np.uint32)
        self.value = float(value)
        self.calls: list[tuple[float | np.ndarray, bool, float]] = []

    def encode(self, stimulus, mirrored: bool = False, dt_ms: float = 20.0):
        self.calls.append((stimulus, mirrored, dt_ms))
        if isinstance(stimulus, np.ndarray) and stimulus.ndim == 2:
            indices = np.zeros(0, dtype=np.uint32)
            values = np.zeros(0, dtype=np.float32)
        else:
            indices = self.node_indices.copy()
            values = np.full(
                indices.shape, self.value, dtype=np.float32
            )
        return indices, values

    def reset(self) -> None:  # duck-typed; the loop never calls it mid-run
        return None


class FakeBrain:
    """Duck-typed BrainState with a controllable per-tick spike_counts output.

    ``responder(external_drive, call_index) -> counts vector or None``.
    Records every ``advance`` call (duration + drive) and every returned
    counts array, tracks ``t_ms`` (which a ``reset()`` would zero), and counts
    ``reset()`` calls.
    """

    def __init__(self, n: int = 12, responder=None):
        self.n = n
        self.responder = responder
        self.calls: list[dict] = []
        self.returned: list[np.ndarray] = []
        self.t_ms = 0.0
        self.reset_calls = 0

    def advance(self, duration_ms: float, external_drive=None) -> np.ndarray:
        self.calls.append(
            {"duration_ms": duration_ms, "drive": external_drive}
        )
        counts = np.zeros(self.n, dtype=np.int32)
        if self.responder is not None:
            out = self.responder(external_drive, len(self.calls))
            if out is not None:
                counts = np.asarray(out, dtype=np.int32)
        self.returned.append(counts)
        self.t_ms += float(duration_ms)
        return counts

    def reset(self) -> None:
        self.reset_calls += 1


class SpyDecoder(SteeringDecoder):
    """Real decoder that records exactly how ``update`` is invoked."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.update_calls: list[tuple[tuple, dict]] = []

    def update(self, *args, **kwargs):
        self.update_calls.append((args, kwargs))
        return super().update(*args, **kwargs)


class ConstDecoder:
    """Duck-typed decoder returning a constant action (clipping tests)."""

    def __init__(self, value: float):
        self.value = float(value)

    def update(self, spike_counts, dt) -> float:
        return self.value


def make_decoder(n: int = 12, **overrides) -> SpyDecoder:
    """One-neuron-left / one-neuron-right real decoder over a tiny graph."""
    params = dict(
        left_indices=[0],
        right_indices=[1],
        center_bias=0.0,
        response_scale=5.0,
        smoothing_tau_ms=150.0,
        n_neurons=n,
    )
    params.update(overrides)
    return SpyDecoder(**params)


def drive_responder(n: int, right_ticks: int = 10, spikes: int = 10):
    """Spike the RIGHT population while driven for the first ``right_ticks``
    calls, then the LEFT population; zero spikes when the drive is blank."""

    def respond(drive, call_index):
        counts = np.zeros(n, dtype=np.int32)
        values = drive[1] if isinstance(drive, tuple) else drive
        if values is None or np.asarray(values).size == 0 or not np.any(values):
            return counts
        counts[1 if call_index <= right_ticks else 0] = spikes
        return counts

    return respond


class PauseSpyEnv(PongV0):
    """PongV0 that counts ``pause_tick()`` calls."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pause_calls = 0

    def pause_tick(self) -> None:
        self.pause_calls += 1
        return super().pause_tick()


class SpyBrain(BrainState):
    """Real BrainState that counts reset() calls (never mutated arrays)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1
        super().reset()


class DriveCaptureRetina:
    """Wraps a real Retina and captures the drive values of every encode."""

    def __init__(self, inner):
        self.inner = inner
        self.captured: list[np.ndarray] = []

    @property
    def node_indices(self):
        return self.inner.node_indices

    def reset(self) -> None:
        self.inner.reset()

    def encode(self, stimulus, mirrored: bool = False, dt_ms: float = 20.0):
        indices, values = self.inner.encode(
            stimulus, mirrored=mirrored, dt_ms=dt_ms
        )
        self.captured.append(np.array(values, copy=True))
        return indices, values

    def encode_image(self, image, dt_ms: float = 20.0):
        return self.inner.encode_image(image, dt_ms=dt_ms)


def make_v0_components(n: int = 12):
    """Fresh fakes for one V0 run (stateful components must not be shared)."""
    brain = FakeBrain(n=n, responder=drive_responder(n))
    retina = FakeRetina(node_indices=(0, 1), value=100.0)
    decoder = make_decoder(n=n)
    return brain, retina, decoder


# ----------------------------------------------------------------------------
# V0: closed-loop plumbing (§32.3/§32.4), clipping, recorder, §48, §33, §37
# ----------------------------------------------------------------------------


def test_v0_paddle_velocity_sign_follows_fake_spikes(tmp_path):
    """§32.3/§32.4 plumbing: right-population spikes -> paddle +y, then
    left-population spikes -> paddle -y; the decoder only ever sees
    (spike_counts, dt)."""
    n = 12
    graph = tiny_graph(n)
    pong = load_yaml("pong")
    env = PongV0(pong, seed=42)
    brain, retina, decoder = make_v0_components(n)

    result = run_v0(
        duration_s=0.8,  # 40 ticks: 10 right-spike ticks, then left
        game_seed=42,
        brain_seed=1001,
        record=True,
        name="v0-sign",
        runs_root=tmp_path,
        graph=graph,
        brain=brain,
        retina=retina,
        decoder=decoder,
        env=env,
    )
    assert result.run_dir is not None
    run = RunRecorder.load(result.run_dir)
    actions = run["action_a"]
    paddles = run["paddle_a_y"]

    # First 10 driven ticks: right population spikes -> positive action.
    assert np.all(actions[1:10] > 0.0)
    # Later driven ticks: left population spikes -> negative action.
    assert np.all(actions[25:35] < 0.0)
    # §32.4: the neural output controls paddle velocity (up, then down).
    assert paddles[10] > paddles[1]
    assert paddles[35] < paddles[10]
    # Every recorded action is a clipped tanh-range float.
    assert np.all(np.abs(actions) <= 1.0)
    # §32.5 plumbing: paddle movement changes the subsequent target error.
    assert np.all(np.abs(run["visual_target_a"]) <= 1.0)

    # §56.9/§32.6: update() received ONLY (spike_counts, dt_ms), positionally,
    # and exactly the arrays this brain produced (never any game state).
    assert len(decoder.update_calls) == result.n_ticks
    for i, (args, kwargs) in enumerate(decoder.update_calls):
        assert kwargs == {}
        assert len(args) == 2
        counts, dt = args
        assert isinstance(counts, np.ndarray) and counts.ndim == 1
        assert dt == pytest.approx(20.0)
        assert counts is brain.returned[i]


def test_v0_action_clipped_to_unit_range(tmp_path):
    """A decoder output outside [-1, 1] is clipped at the runtime boundary."""
    pong = load_yaml("pong")
    for value, expected in ((5.0, 1.0), (-5.0, -1.0)):
        env = PongV0(pong, seed=7)
        result = run_v0(
            duration_s=0.06,  # 3 ticks
            game_seed=7,
            record=False,
            graph=tiny_graph(),
            brain=FakeBrain(n=12),
            retina=FakeRetina(),
            decoder=ConstDecoder(value),
            env=env,
        )
        assert result.n_ticks == 3
        assert result.summary["hit_count"] == 0
        # The env's own clamp and the runtime clip agree on the bound.
        assert result.summary["outer_ticks"] == 3
        # Re-run with recording to inspect the stored action values.
        result2 = run_v0(
            duration_s=0.06,
            game_seed=7,
            record=True,
            name="v0-clip",
            runs_root=tmp_path,
            graph=tiny_graph(),
            brain=FakeBrain(n=12),
            retina=FakeRetina(),
            decoder=ConstDecoder(value),
            env=PongV0(pong, seed=7),
        )
        run = RunRecorder.load(result2.run_dir)
        assert np.all(run["action_a"] == expected)


def test_v0_recorder_run_directory_fields(tmp_path):
    """§46/§47: recorded runs carry every compact field, extras, bounded
    sampled sets, and §31 summary counters."""
    n = 12
    graph = tiny_graph(n)
    brain, retina, decoder = make_v0_components(n)
    result = run_v0(
        duration_s=0.2,  # 10 ticks
        game_seed=42,
        brain_seed=1001,
        record=True,
        name="v0-fields",
        runs_root=tmp_path,
        graph=graph,
        brain=brain,
        retina=retina,
        decoder=decoder,
        env=PongV0(load_yaml("pong"), seed=42),
    )
    run = RunRecorder.load(result.run_dir)

    for field in TICK_FIELDS:
        assert field in run.fields
    assert {"paused", "blank"} <= set(run.fields)
    assert run.n_ticks == 10
    assert run.summary["version_label"] == "V0"
    assert run.summary["outer_ticks"] == 10
    assert run.summary["simulated_duration_s"] == pytest.approx(0.2)
    for key in ("score_a", "score_b", "hit_count", "miss_count", "serve_count"):
        assert key in run.summary
    assert run.config["run"]["seeds"] == {"game_seed": 42, "brain_seed": 1001}
    assert run.config["run"]["decoder_info"]["type"] == "SpyDecoder"

    # Bounded sampled-activity sets: <= 64 neurons, one row per tick.
    for name in ("visual_a", "descending_a"):
        assert name in run.sampled_activity
        rows = run.sampled_activity[name]
        assert rows.shape == (10, run.sampled_indices[name].size)
        assert rows.shape[1] <= 64
    assert run.sampled_indices["visual_a"].size == 2  # both fake photoreceptors
    assert run.sampled_indices["descending_a"].size <= 64

    # Active ticks: targets are the normalized errors actually encoded.
    targets = run["visual_target_a"]
    assert np.all(np.abs(targets) <= 1.0)


def test_v0_determinism_bit_identical_ticks(tmp_path):
    """§48/§56.11: same seeds + components -> bit-identical recorded ticks."""

    def one_run(tag: str):
        brain, retina, decoder = make_v0_components(12)
        return run_v0(
            duration_s=0.3,
            game_seed=42,
            brain_seed=1001,
            record=True,
            name=tag,
            runs_root=tmp_path,
            graph=tiny_graph(),
            brain=brain,
            retina=retina,
            decoder=decoder,
            env=PongV0(load_yaml("pong"), seed=42),
        )

    first = one_run("det-a")
    second = one_run("det-b")
    assert first.run_dir != second.run_dir
    run_a = RunRecorder.load(first.run_dir)
    run_b = RunRecorder.load(second.run_dir)
    assert run_a.fields == run_b.fields
    for field in run_a.fields:
        a, b = run_a[field], run_b[field]
        assert a.dtype == b.dtype
        assert np.array_equal(a, b), f"tick field {field} diverged"


def test_v0_blackout_blanks_visual_drive(tmp_path):
    """§33 plumbing: blackout replaces the visual drive with black — the loop
    still runs, but no spikes reach the decoder and no target is recorded."""
    pong = load_yaml("pong")

    def one_run(blackout: bool, tag: str):
        brain, retina, decoder = make_v0_components(12)
        return (
            run_v0(
                duration_s=0.2,
                game_seed=42,
                brain_seed=1001,
                record=True,
                blackout=blackout,
                name=tag,
                runs_root=tmp_path,
                graph=tiny_graph(),
                brain=brain,
                retina=retina,
                decoder=decoder,
                env=PongV0(pong, seed=42),
            ),
            brain,
        )

    (normal, brain_n) = one_run(False, "v0-normal")
    (blacked, brain_b) = one_run(True, "v0-black")
    run_n = RunRecorder.load(normal.run_dir)
    run_k = RunRecorder.load(blacked.run_dir)

    assert normal.n_ticks == blacked.n_ticks == 10
    # Normal run: drive present, right population spikes, paddle +y.
    assert np.all(run_n["blank"] == 0.0)
    assert np.all(run_n["action_a"] > 0.0)
    # Blackout run: blank extra column set, no target, no spikes, no motion.
    assert np.all(run_k["blank"] == 1.0)
    assert np.all(run_k["visual_target_a"] == 0.0)
    assert np.all(run_k["action_a"] == 0.0)
    assert np.all(brain_b.returned[-1] == 0)
    # The two runs' visual drives genuinely differ (§33 premise).
    assert not np.array_equal(run_n["action_a"], run_k["action_a"])


def test_v0_pause_after_miss_is_blank_and_frozen(tmp_path):
    """§37: a miss schedules exactly ``pause_ticks`` blank ticks — the env is
    not stepped (ball frozen, pause_tick called), the brain gets zero drive,
    and the decoder still sees decaying spike counts."""
    n = 12
    pong = load_yaml("pong")
    env = PauseSpyEnv(pong, seed=42)
    # Ball just left of the paddle plane, high above the paddle: a guaranteed
    # left-edge miss within ~8 ticks; the fresh serve follows immediately.
    env._set_ball(-0.90, 0.60, -0.75, 0.0)

    pause_ticks = 4
    brain = FakeBrain(n=n, responder=drive_responder(n))
    decoder = make_decoder(n=n)
    result = run_v0(
        duration_s=0.6,  # 30 ticks
        game_seed=42,
        record=True,
        pause_ticks=pause_ticks,
        name="v0-pause",
        runs_root=tmp_path,
        graph=tiny_graph(n),
        brain=brain,
        retina=FakeRetina(node_indices=(0, 1), value=100.0),
        decoder=decoder,
        env=env,
    )
    assert result.run_dir is not None
    assert env.pause_calls == pause_ticks
    run = RunRecorder.load(result.run_dir)

    paused = run["paused"]
    ones = np.flatnonzero(paused == 1.0)
    assert ones.size == pause_ticks
    assert np.all(np.diff(ones) == 1), "pause ticks must be contiguous"
    assert np.all(run["blank"][ones] == 1.0)
    # The ball is frozen during the pause (env not stepped).
    ball_x = run["ball_x"][ones]
    assert np.all(ball_x == ball_x[0])
    # The brain received zero visual drive on every pause tick (black image
    # in, empty zero drive out) while still advancing.
    assert len(brain.calls) == result.n_ticks
    for tick_index in ones:
        call = brain.calls[tick_index]
        values = np.asarray(call["drive"][1])
        assert values.size == 0 or np.all(values == 0)
    # The env re-served at the miss: initial serve + one re-serve.
    assert result.summary["serve_count"] == 2
    assert result.summary["miss_count"] == 1


def test_v0_missing_decoder_fails_with_stage6_message(tmp_path):
    """Until Stage 6 writes decoder_neurons.json, the runtime fails loudly
    with the calibration pointer (never silently)."""
    with pytest.raises(FileNotFoundError, match="Stage 6"):
        run_v0(
            duration_s=0.1,
            game_seed=42,
            record=False,
            graph=tiny_graph(),
            brain=FakeBrain(n=12),
            retina=FakeRetina(),
            decoder=None,
            env=PongV0(load_yaml("pong"), seed=42),
            processed_dir=tmp_path,  # no decoder_neurons.json here
        )


# ----------------------------------------------------------------------------
# V1: shared graph, state independence, mirror, match end, §37 policy
# ----------------------------------------------------------------------------


def test_v1_shared_graph_and_independent_states():
    """§34/§56.3/§56.4: both brains reference one graph object, never mutate
    its arrays, and divergent drive moves only the driven state."""
    n = 12
    graph = tiny_graph(n)
    snapshot = {
        "row_ptr": graph.row_ptr.copy(),
        "dest": graph.dest.copy(),
        "weight": graph.weight.copy(),
        "body_ids": graph.body_ids.copy(),
    }
    # The frozen closed-loop baseline is background ON (config/brain.yaml,
    # docs/DECISIONS.md D5), but THIS test verifies exact-rest state
    # independence (§56.4), which requires the undriven brain to sit at EXACT
    # rest — so the background is explicitly OFF for this synthetic check.
    brain_cfg = {
        **load_yaml("brain"),
        "background_rate_hz": 0.0,
        "background_gain": 0.0,
    }
    brain_a = BrainState(graph, brain_cfg, seed=1001)
    brain_b = BrainState(graph, brain_cfg, seed=2001)

    class OneSidedRetina(FakeRetina):
        """Drives only when allowed: fly A yes, fly B no."""

        def __init__(self, active: bool):
            super().__init__(node_indices=(1,), value=100.0)
            self.active = active

        def encode(self, stimulus, mirrored=False, dt_ms=20.0):
            if not self.active:
                stimulus = np.zeros((4, 8), dtype=np.uint8)
            return super().encode(stimulus, mirrored=mirrored, dt_ms=dt_ms)

    params = lc.TickParams(
        dt_s=0.02,
        dt_ms=20.0,
        view_span=0.75,
        image_width=8,
        image_height=4,
        pause_ticks=2,
    )
    env = PongV1(load_yaml("pong"), seed=11)
    flies = (
        lc.FlyBinding("a", brain_a, OneSidedRetina(True), make_decoder(n=n)),
        lc.FlyBinding(
            "b", brain_b, OneSidedRetina(False), make_decoder(n=n), mirrored=True
        ),
    )
    ticks = lc.run_outer_loop(env, flies, params, n_ticks=10)

    # One shared graph instance; dynamic arrays are NOT shared or copied.
    assert brain_a.graph is graph
    assert brain_b.graph is graph
    assert brain_a.graph is brain_b.graph
    assert brain_a.v is not brain_b.v
    assert ticks == 10
    # §56.3: graph arrays bitwise unchanged.
    for key, before in snapshot.items():
        assert np.array_equal(before, getattr(graph, key))
    # §56.4 plumbing: divergent input -> only fly A's state left rest
    # (background is off, so the undriven brain sits at EXACT rest).
    v_rest = np.float32(brain_cfg["v_rest"])
    assert not np.all(brain_a.v == v_rest)
    assert np.all(brain_b.v == v_rest)
    assert brain_a.total_spikes > 0
    assert brain_b.total_spikes == 0


def test_v1_mirror_recorded_targets_and_retina_pairing():
    """§16/§35/§56.6: on symmetric geometry, fly B's recorded visual target is
    the negated normalized A-style error, and its retina is called with the
    mirrored pairing (encode(-e_B_style, mirrored=True))."""
    params = lc.TickParams(
        dt_s=0.02,
        dt_ms=20.0,
        view_span=0.75,
        image_width=8,
        image_height=4,
        pause_ticks=2,
    )
    env = PongV1(load_yaml("pong"), seed=3)
    env._set_ball(0.0, 0.3, 0.75, 0.0)  # symmetric: both paddles at 0
    env._set_paddles(a_y=0.0, b_y=0.0)

    retina_a = FakeRetina(node_indices=(0, 1))
    retina_b = FakeRetina(node_indices=(0, 1))
    brains = (FakeBrain(n=12), FakeBrain(n=12))
    decoders = (make_decoder(), make_decoder())
    flies = (
        lc.FlyBinding("a", brains[0], retina_a, decoders[0], mirrored=False),
        lc.FlyBinding("b", brains[1], retina_b, decoders[1], mirrored=True),
    )
    result = lc.outer_tick(env, flies, params, t=0.02)

    e_a_style = 0.3 / 0.75
    assert result.flies[0].visual_target == pytest.approx(e_a_style)
    assert result.flies[1].visual_target == pytest.approx(-e_a_style)
    # The §16+§35 pairing: A encodes +e unmirrored; B encodes -e mirrored.
    assert retina_a.calls == [(pytest.approx(e_a_style), False, 20.0)]
    assert retina_b.calls == [(pytest.approx(-e_a_style), True, 20.0)]
    # Both brains advanced one full outer tick.
    assert brains[0].t_ms == pytest.approx(20.0)
    assert brains[1].t_ms == pytest.approx(20.0)


def test_v1_match_ends_at_target_score_and_pauses_between_points(tmp_path):
    """§40/§58.9: the match ends exactly at target_score; the §37 pause runs
    between points but not after the match-ending point."""
    pong = {**load_yaml("pong"), "target_score": 2}
    brains = (FakeBrain(n=12), FakeBrain(n=12))
    retinas = (FakeRetina(), FakeRetina())
    decoders = (ConstDecoder(0.0), ConstDecoder(0.0))  # paddles never move

    result = run_v1(
        duration_s=None,  # run until the match ends
        game_seed=42,
        target_score=2,
        pause_ticks=2,
        record=True,
        name="v1-match",
        runs_root=tmp_path,
        graph=tiny_graph(),
        brain_a=brains[0],
        brain_b=brains[1],
        retina_a=retinas[0],
        retina_b=retinas[1],
        decoder_a=decoders[0],
        decoder_b=decoders[1],
        env=None,
    )
    assert result.summary["done"] is True
    # The winner reached the target; the loser may already have points.
    assert max(result.summary["score_a"], result.summary["score_b"]) == 2
    assert result.summary["score_a"] + result.summary["score_b"] >= 2
    assert result.summary["winner"] in ("a", "b")

    run = RunRecorder.load(result.run_dir)
    paused = run["paused"]
    # One pause of the requested length after every point except the last:
    # 3 total points -> exactly two inter-point pauses (the match ends on the
    # final scoring tick, before any post-match pause).
    pause_runs = np.flatnonzero(np.diff(np.r_[0.0, paused, 0.0]) != 0)
    n_points = result.summary["score_a"] + result.summary["score_b"]
    assert paused.sum() == (n_points - 1) * 2.0
    assert len(pause_runs) == 2 * (n_points - 1)  # one rise + one fall each
    # §37: neither brain was ever reset, and both advanced through every
    # tick, including the pause ticks (t_ms would be smaller after a reset).
    for brain in brains:
        assert brain.reset_calls == 0
        assert brain.t_ms == pytest.approx(result.n_ticks * 20.0)


def test_v1_no_brain_reset_between_points_real_kernels():
    """§37 with real kernels: drive both flies (their decoders pin the
    paddles, so every serve is missed) — the match completes without a single
    brain reset; t_ms stays exactly ticks x 20 ms, which any reset would
    zero, and both brains actually spiked."""
    n = 12
    graph = tiny_graph(n)
    brain_cfg = load_yaml("brain")
    brain_a = SpyBrain(graph, brain_cfg, seed=1001)
    brain_b = SpyBrain(graph, brain_cfg, seed=2001)

    result = run_v1(
        duration_s=None,
        game_seed=42,
        target_score=2,
        pause_ticks=3,
        record=False,
        graph=graph,
        brain_a=brain_a,
        brain_b=brain_b,
        retina_a=FakeRetina(node_indices=(1,), value=100.0),
        retina_b=FakeRetina(node_indices=(1,), value=100.0),
        decoder_a=make_decoder(n=n),  # node 1 spikes -> action +1 (pinned up)
        decoder_b=make_decoder(n=n),
        env=PongV1({**load_yaml("pong"), "target_score": 2}, seed=42),
    )
    assert result.summary["done"] is True
    assert result.n_ticks > 0
    for brain in (brain_a, brain_b):
        assert brain.reset_calls == 0  # §37: no reset between points
        assert brain.t_ms == pytest.approx(result.n_ticks * 20.0)
        assert brain.total_spikes > 0


# ----------------------------------------------------------------------------
# No hidden controller (§32.6, §56.9)
# ----------------------------------------------------------------------------

FORBIDDEN_STATE_NAMES = frozenset(
    {
        "ball_x",
        "ball_y",
        "ball_vx",
        "ball_vy",
        "paddle_a_y",
        "paddle_b_y",
        "left_paddle_y",
        "right_paddle_y",
        "serve_direction",
        "rally_hits",
    }
)

# Game geometry may be read ONLY by the documented §16 error function.
ALLOWED_GEOMETRY_READS = {("loop_common.py", "raw_egocentric_error")}


def _forbidden_geometry_reads(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[str, str | None, int, str]] = []

    def visit(node, func_name):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, child.name)
                continue
            name = None
            if isinstance(child, ast.Attribute):
                name = child.attr
            elif isinstance(child, ast.Name):
                name = child.id
            if name in FORBIDDEN_STATE_NAMES:
                found.append((path.name, func_name, child.lineno, name))
            visit(child, func_name)

    visit(tree, None)
    return found


def test_no_hidden_controller_runtime_ast():
    """§32.6: runtime modules never read ball/paddle/trajectory state outside
    the documented §16 error computation. (Scores and hit/miss counters are
    §31 telemetry and are not part of this forbidden set — they can never
    reach the decoder, which the spy test above proves.)"""
    runtime_dir = Path(v0_module.__file__).resolve().parent
    assert Path(v1_module.__file__).resolve().parent == runtime_dir
    offenders: list[tuple[str, str | None, int, str]] = []
    for module_name in ("loop_common.py", "v0.py", "v1.py"):
        for entry in _forbidden_geometry_reads(runtime_dir / module_name):
            if (entry[0], entry[1]) not in ALLOWED_GEOMETRY_READS:
                offenders.append(entry)
    assert not offenders, (
        "game geometry read outside loop_common.raw_egocentric_error: "
        f"{offenders}"
    )
    # Sanity: the allowed function really does the two §16 reads.
    allowed = _forbidden_geometry_reads(
        runtime_dir / "loop_common.py"
    )
    assert any(func == "raw_egocentric_error" for _, func, _, _ in allowed)


def test_decoder_population_load_matches_json_schema(tmp_path):
    """The synthetic decoder JSON fixture follows the documented schema and
    loads through the frozen API (used by the slow real-graph test)."""
    payload = {
        "left_population": [0],
        "right_population": [1],
        "center_bias": 0.0,
        "response_scale": 5.0,
        "smoothing_tau_ms": 150.0,
    }
    path = tmp_path / "decoder_neurons.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    decoder = SteeringDecoder.load(path, n_neurons=12)
    assert list(decoder.left_indices) == [0]
    assert list(decoder.right_indices) == [1]
    assert decoder.to_dict() == payload


# ----------------------------------------------------------------------------
# Slow real-graph integration (skipped without data/processed)
# ----------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.skipif(
    not (DATA_PROCESSED / "graph_row_ptr.npy").is_file()
    or not (DATA_PROCESSED / "visual_input_map.parquet").is_file(),
    reason="real MaleCNS processed data not present",
)
def test_slow_real_graph_v0_determinism_and_blackout(tmp_path):
    """Real graph + retina + kernel with a synthetic decoder JSON: §48
    bit-identical ticks across runs, and §33 — blackout replaces the target
    scene with the no-target steady state (uniform tonic illumination under
    the FROZEN dark_on_background encoder, Stage 5 / Revision 2.2) that the
    normal run's dark target spot breaks."""
    pong = load_yaml("pong")
    brain_cfg = load_yaml("brain")
    blank_drive = float(load_yaml("vision")["background_drive"]) * float(
        brain_cfg["input_gain"]
    )
    from flypong.vision.retina import Retina  # imported late: Stage 5 WIP safe

    decoder_path = tmp_path / "decoder_neurons.json"
    decoder_path.write_text(
        json.dumps(
            {
                "left_population": [7351],
                "right_population": [7352],
                "center_bias": 0.0,
                "response_scale": 5.0,
                "smoothing_tau_ms": 150.0,
            }
        ),
        encoding="utf-8",
    )

    graph = ConnectomeGraph.load(DATA_PROCESSED)  # immutable; shared on purpose

    def one_run(blackout: bool, tag: str):
        retina = DriveCaptureRetina(
            Retina(DATA_PROCESSED / "visual_input_map.parquet")
        )
        brain = BrainState(graph, brain_cfg, seed=1001)
        decoder = SteeringDecoder.load(decoder_path)
        env = PongV0(pong, seed=42)
        return (
            run_v0(
                duration_s=0.1,  # 5 ticks
                game_seed=42,
                brain_seed=1001,
                record=True,
                blackout=blackout,
                name=tag,
                runs_root=tmp_path,
                graph=graph,
                brain=brain,
                retina=retina,
                decoder=decoder,
                env=env,
            ),
            retina,
        )

    run_a_res, retina_a = one_run(False, "slow-a")
    run_b_res, retina_b = one_run(False, "slow-b")
    recorded_a = RunRecorder.load(run_a_res.run_dir)
    recorded_b = RunRecorder.load(run_b_res.run_dir)
    assert recorded_a.fields == recorded_b.fields
    for field_name in recorded_a.fields:
        assert np.array_equal(recorded_a[field_name], recorded_b[field_name])

    # Normal run: real photoreceptor drive is nonzero (center target).
    assert retina_a.captured[0].size > 0
    assert float(np.max(np.abs(retina_a.captured[0]))) > 0.0

    # Blackout run: the black image decays the low-pass to the no-target
    # steady state — uniform tonic background (dark_on_background encodes a
    # black scene as background_drive everywhere, retina docstring) — while
    # the loop still runs.
    run_k_res, retina_k = one_run(True, "slow-k")
    assert run_k_res.n_ticks == run_a_res.n_ticks
    assert all(
        np.all(np.asarray(v) == np.float32(blank_drive)) for v in retina_k.captured
    )
    recorded_k = RunRecorder.load(run_k_res.run_dir)
    assert np.all(recorded_k["blank"] == 1.0)
    assert not np.array_equal(
        retina_a.captured[0], retina_k.captured[0]
    )
