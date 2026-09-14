"""Per-brain dynamic state arrays (Stage 3; PLAN §7.3, §12, §34).

Holds v, synaptic current, refractory counters, the delay ring buffer, the
active-set flag, and per-advance spike counts. Two brain states reference one
shared immutable graph but never share mutable arrays, and never mutate the
graph arrays (PLAN §34, §56.3–56.4): the kernel (flypong/brain/simulator.py)
only *reads* ``graph.row_ptr / dest / weight``.

All dynamic arrays are float32 / compact integer dtypes (PLAN §7.3, §51.3):

    v                 float32[N]   membrane potential, initialized v_rest
    syn_current       float32[N]   synaptic current g (mV-equivalent units)
    refractory_steps  int32[N]     remaining frozen substeps (0 = free)
    awake             uint8[N]     active-set flag (see simulator.py)
    _ring             list[list]   delay ring: per-slot pending spike sources

The per-neuron spike counts for the current outer tick are produced by
:meth:`BrainState.advance` (which delegates to
:func:`flypong.brain.simulator.advance`) and are NOT retained per substep —
no full raster (PLAN §12).

This class knows nothing about Pong, ball, paddle, score, or game state
(PLAN §24 anti-cheating boundary).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from flypong.brain.simulator import advance as _advance
from flypong.logging_util import get_logger

__all__ = ["BrainState"]

log = get_logger("flypong.brain.state")


def _cfg(config: Mapping[str, Any], key: str, default):
    """Fetch ``key`` from a plain dict or DotConfig with a default."""
    if config is None:
        return default
    try:
        value = config.get(key, default)
    except AttributeError:
        value = default
    return default if value is None else value


def _mb(num_bytes: float) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MB"


class BrainState:
    """Dynamic per-fly neural state over a shared connectome graph.

    Parameters
    ----------
    graph:
        A :class:`~flypong.connectome.graph.ConnectomeGraph`. Its arrays are
        shared by reference and never mutated.
    config:
        Mapping of neural parameters (the ``config/brain.yaml`` mapping —
        plain dict or :class:`~flypong.config.DotConfig`). Required keys:
        ``v_rest, v_reset, v_thresh, tau_m_ms, tau_syn_ms, refractory_ms,
        delay_ms, w_syn_mV, dt_ms``. Optional: ``background_rate_hz``,
        ``background_gain``, ``v_snap_eps_mV``, ``g_snap_eps_mV``.
    seed:
        Seed for this brain's RNG (PLAN §39 ``brain_a_seed``/``brain_b_seed``).
        The RNG is consumed only by the optional Poisson background, so with
        ``background_rate_hz: 0.0`` (the default) trajectories are fully
        deterministic and the seed does not matter.

    Raises
    ------
    ValueError
        On missing keys or physically inconsistent parameters.
    """

    def __init__(self, graph, config: Mapping[str, Any], seed: int):
        self.graph = graph  # shared by reference; NEVER mutated
        self.seed = int(seed)

        missing = [
            k
            for k in (
                "v_rest",
                "v_reset",
                "v_thresh",
                "tau_m_ms",
                "tau_syn_ms",
                "refractory_ms",
                "delay_ms",
                "w_syn_mV",
                "dt_ms",
            )
            if _cfg(config, k, None) is None
        ]
        if missing:
            raise ValueError(
                "brain config is missing required key(s): " + ", ".join(missing)
            )

        self.v_rest = float(_cfg(config, "v_rest", -52.0))
        self.v_reset = float(_cfg(config, "v_reset", self.v_rest))
        self.v_thresh = float(_cfg(config, "v_thresh", -45.0))
        self.tau_m_ms = float(_cfg(config, "tau_m_ms", 20.0))
        self.tau_syn_ms = float(_cfg(config, "tau_syn_ms", 5.0))
        self.refractory_ms = float(_cfg(config, "refractory_ms", 2.2))
        self.delay_ms = float(_cfg(config, "delay_ms", 1.8))
        self.w_syn_mV = float(_cfg(config, "w_syn_mV", 0.275))
        self.dt_ms = float(_cfg(config, "dt_ms", 0.1))
        self.background_rate_hz = float(
            _cfg(config, "background_rate_hz", 0.0)
        )
        self.background_gain = float(_cfg(config, "background_gain", 250.0))
        self.v_snap_eps_mV = float(_cfg(config, "v_snap_eps_mV", 1e-4))
        self.g_snap_eps_mV = float(_cfg(config, "g_snap_eps_mV", 1e-6))

        if self.dt_ms <= 0:
            raise ValueError(f"dt_ms must be > 0, got {self.dt_ms}")
        if self.tau_m_ms <= 0 or self.tau_syn_ms <= 0:
            raise ValueError("tau_m_ms and tau_syn_ms must be > 0")
        if self.refractory_ms < 0 or self.delay_ms < 0:
            raise ValueError("refractory_ms and delay_ms must be >= 0")
        if not (self.v_rest < self.v_thresh and self.v_reset < self.v_thresh):
            raise ValueError(
                "inconsistent potentials: need v_rest < v_thresh and "
                f"v_reset < v_thresh (got v_rest={self.v_rest}, "
                f"v_reset={self.v_reset}, v_thresh={self.v_thresh})"
            )
        if self.background_rate_hz < 0:
            raise ValueError("background_rate_hz must be >= 0")

        self.n = graph.n_neurons

        # float32 kernel constants (computed once in float64, then cast —
        # see simulator.py for the exact-update formulas).
        dt = self.dt_ms
        c_v64 = float(np.exp(-dt / self.tau_m_ms))
        c_gsyn64 = float(np.exp(-dt / self.tau_syn_ms))
        c_g64 = c_v64 * (
            np.exp(dt / self.tau_m_ms - dt / self.tau_syn_ms) - 1.0
        ) / (1.0 - self.tau_m_ms / self.tau_syn_ms)
        self.c_v = np.float32(c_v64)
        self.c_g = np.float32(c_g64)
        self.c_gsyn = np.float32(c_gsyn64)
        self.k_ext = np.float32(1.0 - c_v64)
        self.v_rest_f32 = np.float32(self.v_rest)
        self.v_reset_f32 = np.float32(self.v_reset)
        self.v_thresh_f32 = np.float32(self.v_thresh)
        self.w_syn_f32 = np.float32(self.w_syn_mV)
        self.v_snap_f32 = np.float32(self.v_snap_eps_mV)
        self.g_snap_f32 = np.float32(self.g_snap_eps_mV)
        self.poisson_weight_f32 = np.float32(
            self.w_syn_mV * self.background_gain
        )

        # Substep bookkeeping.
        self.refractory_steps_max = max(1, int(round(self.refractory_ms / dt)))
        # delay ring: >= 1 slot; a spike enqueued at substep s is delivered at
        # the start of substep s + delay_steps.
        self.delay_steps = max(1, int(round(self.delay_ms / dt)))

        # Dynamic state (PLAN §7.3). v starts at rest, everything else at 0.
        self.v = np.full(self.n, self.v_rest_f32, dtype=np.float32)
        self.syn_current = np.zeros(self.n, dtype=np.float32)
        self.refractory_steps = np.zeros(self.n, dtype=np.int32)
        self.awake = np.zeros(self.n, dtype=np.uint8)
        self._ring: list[list[np.ndarray]] = [
            [] for _ in range(self.delay_steps)
        ]

        # Clocks and counters.
        self.t_ms = 0.0
        self.total_spikes = 0
        self.last_spike_counts: np.ndarray | None = None

        # Deterministic randomness (PLAN §39): used only by the optional
        # Poisson background.
        self.rng = np.random.default_rng(self.seed)

        self._log_init_stats()

    # -- stepping -----------------------------------------------------------

    def advance(self, duration_ms: float, external_drive=None) -> np.ndarray:
        """Advance by ``duration_ms`` simulated ms; return int32[N] spike
        counts for the call. See :func:`flypong.brain.simulator.advance`."""
        return _advance(self, duration_ms, external_drive)

    def reset(self) -> None:
        """Reset all dynamic state to post-init values (PLAN §37 brain reset
        policy: fresh state per point/match) and re-seed the RNG so a match
        is reproducible from (config, seed) alone (PLAN §39)."""
        self.v.fill(self.v_rest_f32)
        self.syn_current.fill(0)
        self.refractory_steps.fill(0)
        self.awake.fill(0)
        for slot in self._ring:
            slot.clear()
        self.t_ms = 0.0
        self.total_spikes = 0
        self.last_spike_counts = None
        self.rng = np.random.default_rng(self.seed)

    # -- introspection ------------------------------------------------------

    def last_spike_counts_nonzero(self) -> tuple[np.ndarray, np.ndarray]:
        """Compact view of the last advance()'s spikes: (indices, counts)."""
        if self.last_spike_counts is None:
            raise RuntimeError("advance() has not been called yet")
        idx = np.flatnonzero(self.last_spike_counts)
        return idx, self.last_spike_counts[idx]

    def state_memory_bytes(self) -> int:
        """Per-brain dynamic-array footprint in bytes (PLAN §49)."""
        ring_bytes = sum(
            int(a.nbytes) for slot in self._ring for a in slot
        )
        return int(
            self.v.nbytes
            + self.syn_current.nbytes
            + self.refractory_steps.nbytes
            + self.awake.nbytes
            + (self.last_spike_counts.nbytes if self.last_spike_counts is not None else 0)
            + ring_bytes
        )

    def memory_bytes(self) -> int:
        """Total numeric-array footprint attributable to this state, plus the
        shared graph once (PLAN §49: measure, never guess). The graph arrays
        are shared between all brains, so they are reported separately by
        :meth:`describe`; this method counts them once for convenience."""
        return self.state_memory_bytes() + self.graph.memory_bytes()

    def describe(self) -> dict[str, Any]:
        """Summary dict for startup memory statistics (PLAN §49)."""
        return {
            "n_neurons": self.n,
            "n_edges": self.graph.n_edges,
            "dt_ms": self.dt_ms,
            "delay_steps": self.delay_steps,
            "refractory_steps": self.refractory_steps_max,
            "seed": self.seed,
            "graph_memory_bytes": self.graph.memory_bytes(),
            "state_memory_bytes": self.state_memory_bytes(),
        }

    def _log_init_stats(self) -> None:
        """Log memory-relevant stats at startup (PLAN §49)."""
        d = self.graph.describe()
        log.info(
            "BrainState init: neurons=%d edges=%d seed=%d dt_ms=%g "
            "delay_steps=%d refractory_steps=%d",
            self.n,
            d["n_edges"],
            self.seed,
            self.dt_ms,
            self.delay_steps,
            self.refractory_steps_max,
        )
        log.info(
            "BrainState arrays: v=%s syn_current=%s refractory=%s awake=%s "
            "state_total=%s | shared graph=%s",
            _mb(self.v.nbytes),
            _mb(self.syn_current.nbytes),
            _mb(self.refractory_steps.nbytes),
            _mb(self.awake.nbytes),
            _mb(self.state_memory_bytes()),
            _mb(d["memory_bytes"]),
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"BrainState(n={self.n}, t_ms={self.t_ms:.1f}, "
            f"total_spikes={self.total_spikes}, seed={self.seed})"
        )
