"""Fixed neural kernel: event-driven LIF stepping (Stage 3; PLAN §12, §51.4).

One fixed lightweight model (LIF) for both flies: fixed graph, fixed weights,
fixed parameters, no learning, no reward, no weight updates. Propagation is
event-driven by default — only the outgoing edges of neurons that actually
spiked are processed per substep (PLAN §51.4), not a full-graph sparse matvec.
The approach adapts the proven event-driven architecture of
`snedea/flybrain` (`scratch-fly-refs/flybrain/js/sim-worker.js`: propagate
from fired neurons only) and the published Brian2 LIF baseline of
`philshiu/Drosophila_brain_model` (`scratch-fly-refs/Drosophila_brain_model/
model.py`); both MIT. Ported to NumPy, no code copied verbatim.

Model (exactly the philshiu/Kakaria-de Bivort baseline adopted in
``config/brain.yaml``)::

    dv/dt = (v_rest - v + g + I_ext) / tau_m      (unless refractory)
    dg/dt = -g / tau_syn                          (unless refractory)
    spike when v > v_thresh (strict), then v = v_reset, g = 0,
    refractory for refractory_ms

``I_ext`` is the injected-current external drive (frozen
``input_drive_form: injected_current``), in mV-equivalent units, held
constant across all substeps of one :func:`advance` call (PLAN §14: the
observation is built once per outer tick).

Exact-substep integration
-------------------------
Between deliveries the linear system is integrated with the *exact*
exponential update over one substep ``dt`` (all constants precomputed once in
float64, then cast to float32; all state updates run in float32)::

    v' = v_rest + (v - v_rest) * c_v + g * c_g + I_ext * (1 - c_v)
    g' = g * c_gsyn

    c_v    = exp(-dt/tau_m)
    c_g    = exp(-dt/tau_m) * (exp(dt/tau_m - dt/tau_syn) - 1) / (1 - tau_m/tau_syn)
    c_gsyn = exp(-dt/tau_syn)

With ``g == 0`` and ``I_ext == 0`` this reduces exactly to ``v' = v_rest``
when ``v == v_rest`` — so skipping never-touched neurons is exact, not an
approximation, and the network cannot drift.

Snap-to-rest approximation (documented per the Stage 3 task)
------------------------------------------------------------
Float32 state can linger microscopically off rest after input dies out
(geometric decay). Two epsilons from ``config/brain.yaml`` bound this:
``g_snap_eps_mV`` (default 1e-6) zeroes |g| below it after decay, and
``v_snap_eps_mV`` (default 1e-4 mV) snaps |v - v_rest| below it to exactly
``v_rest`` once ``g == 0``. Both are >2 orders of magnitude below one
minimum-synapse delivery (0.275 * log1p(5) ~= 0.49 mV), so the approximation
is far below any physiological effect. Snapped neurons leave the active set
and their arrays are never touched again until new input arrives.

Per-substep order of operations (matches Brian2 with method='linear')
---------------------------------------------------------------------
1. Deliver maturing spikes: for every neuron whose spike (from ``delay_ms``
   ago) matures this substep, add ``w_syn_mV * weight[e]`` (signed float32)
   to ``g[dest[e]]`` over its CSR edge range. Deliveries always apply, even
   to refractory targets (Brian2 ``on_pre='g += w'`` is unconditional).
2. External drive: ``I_ext`` (constant for the whole advance() call) is
   available to the integration step below.
3. Optional Poisson background (``background_rate_hz > 0`` only): Bernoulli
   events per neuron per substep add ``w_syn_mV * background_gain`` directly
   to ``v`` (philshiu ``PoissonInput(target_var='v', ...)`` semantics),
   regardless of refractory state, drawn from the brain's seeded RNG (§39).
4. Integrate ``v`` and ``g`` exactly as above — ONLY for the active set
   (neurons with ``g != 0``, nonzero drive, ``refractory > 0``, or
   ``v != v_rest``); everyone else stays exactly at ``v_rest``.
5. Threshold ``v > v_thresh`` on the integrated set; for spiked neurons set
   ``v = v_reset``, ``g = 0`` (philshiu ``eq_rst``), start the refractory
   counter, and enqueue their outgoing CSR edge ranges into the delay ring
   for delivery ``delay_steps`` substeps later.
6. Decrement refractory counters of neurons that were refractory *before*
   this substep's spikes (giving exactly ``round(refractory_ms/dt_ms)``
   frozen substeps per spike), then accumulate per-neuron spike counts.

Active-set bookkeeping
----------------------
A compact ``awake`` flag (uint8, per BrainState) maintains the invariant
``awake[i] == 1  <=>  (g[i] != 0) or (v[i] != v_rest) or refractory[i] > 0
or (i receives drive this advance)``. It is updated incrementally
(delivery targets, drive indices, spike resets) and cleared when a neuron is
integrated to exact rest with no residual current and no refractory — so the
per-substep cost is one O(N) ``flatnonzero`` pass plus work proportional to
the active set and to delivered edges only. No Python per-edge loops;
delivery accumulations use ``np.add.at`` (sparse firing) or ``np.bincount``
(storm-scale firing), selected by a fixed edge-count threshold.

Determinism (PLAN §39, §56.11)
------------------------------
Identical seeds + inputs give bit-identical trajectories: float32 state
arithmetic with precomputed float32 constants, fixed per-substep operation
order, fixed edge iteration order (CSR ranges concatenated in spiked-neuron
order), and one seeded ``np.random.default_rng`` used only by the optional
Poisson background (with the background off, seeds do not matter — there is
no other stochastic term).

This module knows nothing about Pong, ball, paddle, score, or game state
(PLAN §24 anti-cheating boundary).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from flypong.brain.state import BrainState

__all__ = ["advance"]

#: Above this many delivered edges in one substep, a dense ``np.bincount``
#: accumulation beats sparse ``np.add.at``. Fixed constant (not tuned to
#: anything): both paths are deterministic, and identical inputs always take
#: the identical path, so determinism (§56.11) is unaffected.
_BINCOUNT_EDGE_THRESHOLD = 100_000


def _prepare_drive(state: BrainState, external_drive) -> np.ndarray | None:
    """Normalize ``external_drive`` to a dense float32[N] current array.

    Accepted forms:
      * ``None`` — no drive.
      * ``np.ndarray`` of shape ``(N,)`` — injected current per neuron
        (mV-equivalent units; the caller applies ``input_gain`` via
        :mod:`flypong.brain.input`).
      * ``(indices, values)`` — sparse form; scattered into a dense array.

    The drive is built ONCE per advance() call and held constant across all
    substeps (PLAN §14).
    """
    n = state.n
    if external_drive is None:
        return None
    if isinstance(external_drive, tuple):
        if len(external_drive) != 2:
            raise ValueError(
                "external_drive tuple must be (indices, values); got length "
                f"{len(external_drive)}"
            )
        indices, values = external_drive
        idx = np.asarray(indices)
        if idx.ndim != 1:
            raise ValueError("external_drive indices must be a 1-D array")
        if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n):
            raise ValueError(f"external_drive indices out of range [0, {n})")
        vals = np.asarray(values, dtype=np.float32)
        try:
            vals = np.broadcast_to(vals, idx.shape)
        except ValueError as exc:
            raise ValueError(
                "external_drive values must broadcast to the indices shape"
            ) from exc
        dense = np.zeros(n, dtype=np.float32)
        if idx.size:
            dense[idx] = vals
        drive = dense
    else:
        arr = np.asarray(external_drive, dtype=np.float32)
        if arr.shape != (n,):
            raise ValueError(
                f"external_drive must have shape ({n},); got {arr.shape}"
            )
        drive = arr
    if not np.isfinite(drive).all():
        raise ValueError("external_drive contains NaN or infinite values")
    return drive


def _deliver(state: BrainState, sources: np.ndarray) -> None:
    """Add ``w_syn * weight`` to ``g`` at all targets of ``sources``' spikes.

    Vectorized over the spiked set's CSR edge ranges — no Python per-edge
    loop. ``sources`` holds one entry per matured spike (a neuron that spiked
    several times within the delay window appears once per spike).
    """
    row_ptr = state.graph.row_ptr
    starts = row_ptr[sources]
    ends = row_ptr[sources + 1]
    counts = (ends - starts).astype(np.int64)
    total = int(counts.sum())
    if total == 0:
        return
    starts64 = starts.astype(np.int64)
    cum = np.cumsum(counts)
    # Concatenate the per-neuron ranges [start_i, start_i + count_i) into one
    # index array without Python loops:
    #   element k of range i = start_i - cum_before_i + k
    offsets = np.repeat(starts64 - (cum - counts), counts)
    edge_idx = offsets + np.arange(total, dtype=np.int64)

    dest = state.graph.dest
    weight = state.graph.weight
    targets = dest[edge_idx]
    contributions = state.w_syn_f32 * weight[edge_idx]

    g = state.syn_current
    if total > _BINCOUNT_EDGE_THRESHOLD:
        # Storm-scale delivery: dense accumulation is faster. np.bincount
        # sums in input order (float64), then we cast back to float32.
        g += np.bincount(
            targets, weights=contributions, minlength=state.n
        ).astype(np.float32)
    else:
        # Sparse firing: unbuffered in-place float32 accumulation, no
        # O(N) temporaries. Processes in edge order (deterministic).
        np.add.at(g, targets, contributions)
    # Every target just received current: it must rejoin the active set.
    state.awake[targets] = 1


def advance(
    state: BrainState,
    duration_ms: float,
    external_drive=None,
) -> np.ndarray:
    """Advance the neural state by ``duration_ms`` of simulated time.

    Parameters
    ----------
    state:
        The :class:`~flypong.brain.state.BrainState` to step.
    duration_ms:
        Simulated time to advance in milliseconds; internally split into
        ``round(duration_ms / dt_ms)`` substeps of ``dt_ms``.
    external_drive:
        Injected current (mV-equivalent units), held constant across all
        substeps of this call (PLAN §14). ``None``, a dense ``(N,)`` array,
        or an ``(indices, values)`` pair. ``input_gain`` is applied by the
        caller via :mod:`flypong.brain.input`, not here.

    Returns
    -------
    spike_counts : np.ndarray (int32, shape ``(N,)``)
        Per-neuron spike counts accumulated over this advance() call — one
        entry per outer tick for the decoder and telemetry (PLAN §14, §23).
        No full per-substep raster is retained. Use
        :meth:`BrainState.last_spike_counts_nonzero` for a compact view.

    Raises
    ------
    ValueError
        If ``duration_ms <= 0`` or the drive is malformed.
    """
    if not duration_ms > 0:
        raise ValueError(f"duration_ms must be > 0, got {duration_ms!r}")
    n_steps = int(round(duration_ms / state.dt_ms))
    if n_steps < 1:
        raise ValueError(
            f"duration_ms {duration_ms} is smaller than one substep "
            f"({state.dt_ms} ms)"
        )

    n = state.n
    drive = _prepare_drive(state, external_drive)
    drive_indices = None if drive is None else np.flatnonzero(drive)

    counts = np.zeros(n, dtype=np.int32)
    v = state.v
    g = state.syn_current
    refr = state.refractory_steps
    awake = state.awake
    ring = state._ring
    delay_steps = state.delay_steps

    v_rest = state.v_rest_f32
    v_reset = state.v_reset_f32
    v_thresh = state.v_thresh_f32
    c_v = state.c_v
    c_g = state.c_g
    c_gsyn = state.c_gsyn
    k_ext = state.k_ext  # (1 - c_v): drive current -> per-substep voltage
    g_snap = state.g_snap_f32
    v_snap = state.v_snap_f32

    poisson = state.background_rate_hz > 0.0
    p_event = (
        np.float32(state.background_rate_hz * state.dt_ms / 1000.0)
        if poisson
        else np.float32(0.0)
    )
    poisson_weight = state.poisson_weight_f32
    rng = state.rng

    total_spikes = 0

    for step in range(n_steps):
        slot = step % delay_steps

        # 1. Deliver spikes that matured delay_steps substeps ago.
        pending = ring[slot]
        if pending:
            sources = (
                np.concatenate(pending) if len(pending) > 1 else pending[0]
            )
            pending.clear()
            _deliver(state, sources)

        # 3. Optional Poisson background (philshiu semantics: straight onto
        # v, refractory does not block it). O(N) per substep when enabled.
        if poisson:
            events = rng.random(n) < p_event
            if events.any():
                v[events] += poisson_weight
                awake[events] = 1

        # 4. Active set: integrate ONLY these neurons; everyone else stays
        # exactly at v_rest (see module docstring for exactness/snap notes).
        if drive_indices is not None and drive_indices.size:
            awake[drive_indices] = 1
        idx = np.flatnonzero(awake)
        if idx.size:
            refr_idx = refr[idx]
            integrating = idx[refr_idx == 0]

            if integrating.size:
                vi = v[integrating]
                gi = g[integrating]
                # Exact update for constant drive I (see module docstring):
                #   v' = v_rest + (v - v_rest)*c_v + g*c_g + I*(1 - c_v)
                v_new = v_rest + (vi - v_rest) * c_v + gi * c_g
                if drive is not None:
                    v_new = v_new + drive[integrating] * k_ext
                g_new = gi * c_gsyn

                # Snap-to-rest: drop sub-epsilon residue so settled neurons
                # leave the active set (module docstring).
                tiny_g = np.abs(g_new) < g_snap
                if tiny_g.any():
                    g_new[tiny_g] = 0
                    settled_snap = tiny_g & (np.abs(v_new - v_rest) < v_snap)
                    if settled_snap.any():
                        v_new[settled_snap] = v_rest

                v[integrating] = v_new
                g[integrating] = g_new

                # 5. Threshold on the integrated set (strict >, Brian2).
                spiked_local = v_new > v_thresh
                any_spiked = bool(spiked_local.any())
                if any_spiked:
                    spiked = integrating[spiked_local]
                    v[spiked] = v_reset
                    g[spiked] = 0

                # 6. Refractory: decrement pre-existing counters, then start
                # the new spikes' counters — this ordering gives exactly
                # `refractory_steps_max` frozen substeps per spike.
                refr[idx] = refr_idx - (refr_idx > 0)
                if any_spiked:
                    refr[spiked] = state.refractory_steps_max

                # Settled neurons leave the active set: at exact rest, no
                # residual current, no refractory remaining.
                done_mask = (
                    (v[integrating] == v_rest)
                    & (g[integrating] == 0)
                    & (refr[integrating] == 0)
                )
                if done_mask.any():
                    awake[integrating[done_mask]] = 0

                if any_spiked:
                    # Enqueue outgoing edges: they mature in delay_steps
                    # substeps, i.e. back into this same ring slot.
                    ring[slot].append(spiked)
                    counts[spiked] += 1
                    total_spikes += int(spiked.size)
            else:
                # Everyone active is refractory this substep: frozen (v and
                # g do not integrate, Brian2 `unless refractory`), counters
                # still tick down.
                refr[idx] = refr_idx - 1

    state.t_ms += n_steps * state.dt_ms
    state.total_spikes += total_spikes
    state.last_spike_counts = counts
    return counts
