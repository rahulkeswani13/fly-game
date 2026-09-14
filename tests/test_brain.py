"""Stage 3 neural kernel tests (PLAN §56.3, §56.4, §56.7, §56.11).

Covers, per the Stage 3 task:
  * tiny hand-computable CSR fixture -> known first-spike behavior (§56.7 seed)
  * graph immutability: stepping never mutates graph arrays (§56.3)
  * state independence: two BrainStates on one shared graph (§56.4)
  * determinism: identical config/input/seed -> bit-identical trajectories
    (§56.11), including with the optional Poisson background enabled (§39)
  * slow real-graph integration: photoreceptor drive invariants plus a
    downstream-propagation smoke (§56.7)

All brain-side code must stay free of Pong state (PLAN §24); the decoder API
leakage test lives in tests/test_decoder.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from flypong.brain import input as brain_input
from flypong.brain.state import BrainState
from flypong.config import load_config
from flypong.connectome.graph import ConnectomeGraph

# ---------------------------------------------------------------- fixtures


def star_graph() -> ConnectomeGraph:
    """20 neurons; 0 -> 1..19 (w=100), 5 -> 5 autapse (w=10), 19 -> 0 (w=-50).

    With w_syn = 0.275 mV, one delivered spike from neuron 0 deposits
    g = 27.5 mV at each target (a single pulse peaks just under threshold, so
    targets fire from the second incoming pulse — see the first-spike test).
    """
    n = 20
    src = np.array([0] * 19 + [5, 19], dtype=np.int64)
    dst = np.array(list(range(1, 20)) + [5, 0], dtype=np.int64)
    wts = np.array([100.0] * 19 + [10.0, -50.0], dtype=np.float32)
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


def chain_graph() -> ConnectomeGraph:
    """20 neurons; 0 -> 1 -> 2 (w=100 each); 3..19 have no edges at all."""
    n = 20
    src = np.array([0, 1], dtype=np.int64)
    dst = np.array([1, 2], dtype=np.int64)
    wts = np.array([100.0, 100.0], dtype=np.float32)
    counts = np.bincount(src, minlength=n)
    row_ptr = np.zeros(n + 1, dtype=np.uint64)
    row_ptr[1:] = np.cumsum(counts)
    return ConnectomeGraph(
        row_ptr=row_ptr,
        dest=dst.astype(np.uint32),
        weight=wts,
        body_ids=np.arange(n, dtype=np.uint64) * 10,
    )


def brain_config(**overrides) -> dict:
    """Plain-dict brain config matching config/brain.yaml (philshiu values)."""
    cfg = {
        "v_rest": -52.0,
        "v_reset": -52.0,
        "v_thresh": -45.0,
        "tau_m_ms": 20.0,
        "tau_syn_ms": 5.0,
        "refractory_ms": 2.2,
        "delay_ms": 1.8,
        "w_syn_mV": 0.275,
        "dt_ms": 0.1,
        "background_rate_hz": 0.0,
        "background_gain": 250.0,
        "v_snap_eps_mV": 1e-4,
        "g_snap_eps_mV": 1e-6,
        "input_drive_form": "injected_current",
        "input_gain": 1.0,
    }
    cfg.update(overrides)
    return cfg


@pytest.fixture
def star() -> ConnectomeGraph:
    return star_graph()


def drive_vector(n: int, index: int, current: float) -> np.ndarray:
    drive = np.zeros(n, dtype=np.float32)
    drive[index] = current
    return drive


def first_spike_substeps(state: BrainState, drive, n_substeps: int) -> dict:
    """Advance one substep at a time; return {neuron: first 0-based substep}."""
    first: dict[int, int] = {}
    for t in range(n_substeps):
        counts = state.advance(state.dt_ms, drive)
        for neuron in np.flatnonzero(counts):
            first.setdefault(int(neuron), t)
    return first


# ------------------------------------------------- (a) known first spike


def test_known_first_spike_strong_current(star):
    """A neuron under strong constant current fires at a hand-computable
    substep: v_k = v_rest + I*(1 - c_v^k) crosses v_thresh (exact update)."""
    state = BrainState(star, brain_config(), seed=1)
    I = 50.0
    c_v = np.exp(-0.1 / 20.0)
    k0 = next(k for k in range(1, 1000) if I * (1.0 - c_v**k) > 7.0)
    drive = drive_vector(star.n_neurons, 0, I)

    first = first_spike_substeps(state, drive, n_substeps=k0 + state.delay_steps + 160)

    # Neuron 0 spikes exactly at the hand-computed substep (0-based index:
    # the k0-th update), and no earlier.
    assert first[0] == k0 - 1
    # No downstream neuron can fire before neuron 0's first spike matures
    # (delay ring = delay_steps substeps).
    for neuron in range(1, 20):
        assert first[neuron] >= first[0] + state.delay_steps
    # Downstream neurons do fire within the window (event-driven delivery
    # works end to end).
    assert all(neuron in first for neuron in range(1, 20))


def test_chain_propagation_and_untouched_rest_exact():
    """Chain 0 -> 1 -> 2 propagates in order with >= delay lag; neurons with
    no edges stay BIT-EXACTLY at v_rest (snap-to-rest exactness)."""
    graph = chain_graph()
    state = BrainState(graph, brain_config(), seed=3)
    drive = drive_vector(graph.n_neurons, 0, 50.0)
    first = first_spike_substeps(state, drive, n_substeps=400)

    assert first[0] < first[1] < first[2]
    assert first[1] - first[0] >= state.delay_steps
    assert first[2] - first[1] >= state.delay_steps
    assert all(neuron in first for neuron in (0, 1, 2))
    assert np.all(state.v[3:] == np.float32(-52.0))
    assert np.all(state.syn_current[3:] == 0)


def test_no_spike_below_threshold(star):
    """Sub-threshold current: v follows the exact closed form and never
    spikes, converging to rest + I at steady state."""
    state = BrainState(star, brain_config(), seed=1)
    drive = drive_vector(star.n_neurons, 0, 5.0)  # < 7 mV gap to threshold
    state.advance(50.0, drive)
    assert state.last_spike_counts.sum() == 0
    # Exact solution after 50 ms: v = v_rest + I*(1 - exp(-50/tau_m)).
    expected = -52.0 + 5.0 * (1.0 - np.exp(-50.0 / 20.0))
    assert float(state.v[0]) == pytest.approx(expected, abs=1e-3)
    # Converged steady state (9+ membrane time constants later).
    state.advance(500.0, drive)
    assert state.last_spike_counts.sum() == 0
    assert float(state.v[0]) == pytest.approx(-47.0, abs=1e-3)


# --------------------------------------------- (b) graph immutability §56.3


def _snapshot(graph: ConnectomeGraph) -> list[bytes]:
    return [
        graph.row_ptr.tobytes(),
        graph.dest.tobytes(),
        graph.weight.tobytes(),
        graph.body_ids.tobytes(),
    ]


def test_graph_arrays_immutable_after_stepping(star):
    """Brain A and Brain B cannot mutate graph arrays (PLAN §56.3)."""
    before = _snapshot(star)
    cfg = brain_config()
    a = BrainState(star, cfg, seed=11)
    b = BrainState(star, cfg, seed=12)
    drive = drive_vector(star.n_neurons, 0, 60.0)
    for _ in range(25):  # 25 outer ticks x 20 ms
        a.advance(20.0, drive)
        b.advance(20.0, None)
    assert _snapshot(star) == before


# ------------------------------------------- (c) state independence §56.4


def test_state_independence_one_driven(star):
    """Driving brain A leaves brain B bit-identical to its init state."""
    cfg = brain_config()
    a = BrainState(star, cfg, seed=1)
    b = BrainState(star, cfg, seed=2)
    drive = drive_vector(star.n_neurons, 0, 50.0)
    a.advance(20.0, drive)
    b.advance(20.0, None)
    assert not np.array_equal(a.v, b.v)
    assert np.all(b.v == np.float32(-52.0))
    assert b.last_spike_counts.sum() == 0
    assert a.last_spike_counts.sum() > 0


def test_identical_drive_and_seed_bit_identical(star):
    """Identical drive + seed -> identical trajectories even with irregular
    advance() chunking (§56.4 / §56.11)."""
    cfg = brain_config()
    a = BrainState(star, cfg, seed=7)
    b = BrainState(star, cfg, seed=7)
    drive = drive_vector(star.n_neurons, 0, 45.0)
    for dur in (7.3, 0.1, 33.3, 4.0, 15.0, 0.2):  # irregular chunks
        ca = a.advance(dur, drive)
        cb = b.advance(dur, drive)
        assert ca.tobytes() == cb.tobytes()
    assert a.v.tobytes() == b.v.tobytes()
    assert a.syn_current.tobytes() == b.syn_current.tobytes()


# -------------------------------------------------- (d) determinism §56.11


def test_determinism_same_seed_identical_counts(star):
    cfg = brain_config()
    runs = []
    for _ in range(2):
        s = BrainState(star, cfg, seed=42)
        per_call = [s.advance(20.0, drive_vector(star.n_neurons, 0, 40.0)) for _ in range(10)]
        runs.append(([c.tobytes() for c in per_call], s.v.tobytes()))
    assert runs[0] == runs[1]


def test_determinism_with_poisson_background(star):
    """Poisson background (philshiu semantics, §39): same seed -> bit-identical;
    different seeds -> different trajectories."""
    cfg = brain_config(background_rate_hz=150.0, background_gain=250.0)
    states = [BrainState(star, cfg, seed=s) for s in (5, 5, 6)]
    for s in states:
        for _ in range(10):
            s.advance(2.0, None)  # 20 ms total, Poisson only
    assert states[0].v.tobytes() == states[1].v.tobytes()
    assert states[0].v.tobytes() != states[2].v.tobytes()


# --------------------------------------------- input drive helper (Stage 3)


def test_dense_current_helper():
    dense = brain_input.to_dense_current(10, np.array([2, 7]), 3.0, gain=2.0)
    assert dense.dtype == np.float32
    assert dense[2] == np.float32(6.0) and dense[7] == np.float32(6.0)
    assert dense.sum() == np.float32(12.0)
    with pytest.raises(ValueError, match="out of range"):
        brain_input.to_dense_current(10, np.array([10]), 1.0)
    with pytest.raises(ValueError, match="integers"):
        brain_input.to_dense_current(10, np.array([1.5]), 1.0)
    with pytest.raises(ValueError, match="NaN"):
        brain_input.to_dense_current(10, np.array([1]), np.nan)
    cfg = brain_config()  # input_gain 1.0
    dense2 = brain_input.to_dense_current_from_config(
        10, np.array([0]), 5.0, cfg
    )
    assert dense2[0] == np.float32(5.0)


def test_brain_state_validates_config(star):
    with pytest.raises(ValueError, match="missing required key"):
        BrainState(star, {"dt_ms": 0.1}, seed=1)
    with pytest.raises(ValueError, match="v_thresh"):
        BrainState(star, brain_config(v_thresh=-60.0), seed=1)
    with pytest.raises(ValueError, match="dt_ms"):
        BrainState(star, brain_config(dt_ms=0.0), seed=1)


# ------------------------------- (e) slow real-graph integration (§56.7)


R1R6_COUNT_FOUND = 3377  # neuron_metadata type == "R1-R6" (reported per task)


def _real_graph() -> ConnectomeGraph:
    return ConnectomeGraph.load("data/processed")


def _driven_photoreceptors(n: int, k: int = 2000, seed: int = 12345) -> np.ndarray:
    import polars as pl

    md = pl.read_parquet("data/processed/neuron_metadata.parquet")
    r1r6 = md.filter(pl.col("type") == "R1-R6")["node_index"].to_numpy().astype(np.int64)
    assert r1r6.size == R1R6_COUNT_FOUND
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(r1r6, size=k, replace=False))


@pytest.mark.slow
def test_real_graph_photoreceptor_drive_invariants():
    """2 s simulated, sustained current into 2,000 R1-R6 photoreceptors.

    Asserts the §56.7 smoke invariants: no NaN, finite and sane mean firing
    (< 50 Hz over all neurons), every driven neuron fires, and the (frozen,
    histaminergic -> inhibitory) photoreceptor signal actually DELIVERS to
    non-input neurons (their v is pushed below rest).

    NOTE (reported to the orchestrator): all 3,377 R1-R6 are consensus_nt
    'histamine' -> sign -1 per the frozen §10 policy, so photoreceptor drive
    is inhibitory and cannot make a resting non-input neuron SPIKE. Downstream
    spiking is asserted by the hub-convergent drive test below.
    """
    graph = _real_graph()
    cfg = load_config("brain")
    # §56.3 on the real graph: snapshot copies, compared bit-for-bit after.
    before = (
        graph.row_ptr.copy(),
        graph.dest.copy(),
        graph.weight.copy(),
    )
    driven = _driven_photoreceptors(graph.n_neurons)
    state = BrainState(graph, cfg, seed=1042)
    current = brain_input.to_dense_current_from_config(
        graph.n_neurons, driven, 12.0, cfg
    )

    total = np.zeros(graph.n_neurons, dtype=np.int32)
    duration_s = 2.0
    for _ in range(int(duration_s * 1000 / 20.0)):
        total += state.advance(20.0, current)

    assert not np.isnan(state.v).any()
    assert not np.isnan(state.syn_current).any()
    assert np.isfinite(state.v).all() and np.isfinite(state.syn_current).all()

    mean_rate_hz = total.sum() / graph.n_neurons / duration_s
    assert np.isfinite(mean_rate_hz)
    assert mean_rate_hz < 50.0

    # Every driven photoreceptor fired, at a sane individual rate.
    assert np.all(total[driven] > 0)
    assert total[driven].max() / duration_s < 200.0

    # Inhibition delivered: non-input neurons are demonstrably below rest.
    non_input = np.ones(graph.n_neurons, dtype=bool)
    non_input[driven] = False
    assert np.any(state.v[non_input] < np.float32(-52.0) - 1e-3)

    # Graph untouched (§56.3 on the real graph).
    assert np.array_equal(graph.row_ptr, before[0])
    assert np.array_equal(graph.dest, before[1])
    assert np.array_equal(graph.weight, before[2])
    del before

    downstream = int((total[non_input] > 0).sum())
    # Documented expectation under the frozen sign policy (see docstring);
    # kept as a report, not a hard assert, so the test pins invariants that
    # are purely neural-kernel properties.
    print(f"downstream spiking neurons under photoreceptor drive: {downstream}")


@pytest.mark.slow
def test_real_graph_downstream_propagation_smoke():
    """§56.7 smoke on the real graph: sustained excitatory drive produces
    downstream (non-input) spiking.

    Drive set: the 2,000 strongest-synapse presynaptic partners of node 5
    (a CT1 neuron with in-degree 6,660) — 98% cholinergic, so the frozen sign
    policy makes this drive excitatory and massively convergent.
    """
    graph = _real_graph()
    cfg = load_config("brain")
    hub = 5
    pre_edges = np.flatnonzero(graph.dest == hub)
    sources = np.searchsorted(graph.row_ptr, pre_edges, side="right") - 1
    top = np.argsort(-np.abs(graph.weight[pre_edges]), kind="stable")[:2000]
    driven = np.sort(sources[top])

    state = BrainState(graph, cfg, seed=1042)
    current = brain_input.to_dense_current_from_config(
        graph.n_neurons, driven, 25.0, cfg
    )
    total = np.zeros(graph.n_neurons, dtype=np.int32)
    duration_s = 1.0
    for _ in range(int(duration_s * 1000 / 20.0)):
        total += state.advance(20.0, current)

    assert not np.isnan(state.v).any()
    mean_rate_hz = total.sum() / graph.n_neurons / duration_s
    assert np.isfinite(mean_rate_hz) and mean_rate_hz < 50.0

    non_input = np.ones(graph.n_neurons, dtype=bool)
    non_input[driven] = False
    assert int((total[non_input] > 0).sum()) >= 1  # downstream activity exists
    assert int(total[hub]) >= 1  # the convergence hub itself fires
