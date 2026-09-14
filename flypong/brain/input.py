"""External input drive injection (Stage 3 synthetic / Stage 4 visual; PLAN §10.1).

Applies the frozen input drive form from ``config/brain.yaml``
(``injected_current``) to selected input populations. Stage 3 uses synthetic
current injection for kernel bring-up; Stage 4 routes the retinal encoder
output here. The drive form is frozen before Stage 3 and never tuned against
Pong outcomes (PLAN §10.1, §54).

Anti-cheating API boundary (PLAN §24): this module knows nothing about Pong,
images, ball, paddle, score, or game state — only neuron indices and current
values. Drive values are in mV-equivalent injected-current units; they are
scaled by the frozen ``input_gain`` from ``config/brain.yaml`` (default 1.0)
and enter the membrane equation as an additive current term (see
flypong/brain/simulator.py).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

__all__ = ["DEFAULT_INPUT_GAIN", "input_gain_from_config", "to_dense_current"]

#: Fallback gain; the frozen value lives in config/brain.yaml ``input_gain``.
DEFAULT_INPUT_GAIN = 1.0


def input_gain_from_config(config: Mapping[str, Any] | None) -> float:
    """Return the frozen ``input_gain`` from the brain config (default 1.0)."""
    if config is None:
        return DEFAULT_INPUT_GAIN
    try:
        gain = config.get("input_gain", DEFAULT_INPUT_GAIN)
    except AttributeError:
        gain = DEFAULT_INPUT_GAIN
    if gain is None:
        return DEFAULT_INPUT_GAIN
    gain = float(gain)
    if not np.isfinite(gain):
        raise ValueError(f"input_gain must be finite, got {gain!r}")
    return gain


def to_dense_current(
    n_neurons: int,
    node_indices,
    values,
    gain: float = DEFAULT_INPUT_GAIN,
) -> np.ndarray:
    """Convert ``(node_indices, values)`` into a dense float32[N] current.

    Parameters
    ----------
    n_neurons:
        Number of neurons N; the returned array has shape ``(N,)``.
    node_indices:
        1-D integer array of node indices in ``[0, N)``.
    values:
        Injected current values (mV-equivalent units); scalar or 1-D,
        broadcastable to ``node_indices``' shape.
    gain:
        Multiplicative gain applied to ``values`` (the frozen
        ``input_gain``; use :func:`input_gain_from_config` to read it).

    Returns
    -------
    np.ndarray
        ``float32[N]`` with ``dense[idx] = gain * values`` and zeros
        elsewhere. Unlisted neurons receive zero current.

    Raises
    ------
    ValueError
        On out-of-range/negative indices, non-finite values, or a shape
        mismatch.
    """
    idx = np.asarray(node_indices)
    if idx.ndim != 1:
        raise ValueError("node_indices must be a 1-D array")
    if idx.size:
        if not np.issubdtype(idx.dtype, np.integer):
            raise ValueError(
                f"node_indices must be integers, got dtype {idx.dtype}"
            )
        if int(idx.min()) < 0 or int(idx.max()) >= n_neurons:
            raise ValueError(
                f"node_indices out of range [0, {n_neurons})"
            )
    vals = np.asarray(values, dtype=np.float32) * np.float32(gain)
    try:
        vals = np.broadcast_to(vals, idx.shape)
    except ValueError as exc:
        raise ValueError(
            "values must broadcast to the node_indices shape"
        ) from exc
    if not np.isfinite(vals).all():
        raise ValueError("current values contain NaN or infinite entries")
    dense = np.zeros(n_neurons, dtype=np.float32)
    if idx.size:
        dense[idx] = vals
    return dense


def to_dense_current_from_config(
    n_neurons: int,
    node_indices,
    values,
    config: Mapping[str, Any] | None,
) -> np.ndarray:
    """ :func:`to_dense_current` with the frozen ``input_gain`` from config."""
    return to_dense_current(
        n_neurons,
        node_indices,
        values,
        gain=input_gain_from_config(config),
    )
