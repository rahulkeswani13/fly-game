"""Fixed bilateral steering decoder (Stage 3 API shell; PLAN §20–24).

signed = rate_right - rate_left, center-bias-corrected, response-scale
normalized, tanh-squashed to [-1, +1] (PLAN §23). The formula is FIXED now;
the left/right populations, center bias, and response scale come from
``data/processed/decoder_neurons.json``, which Stage 6
(scripts/calibrate_decoder.py, PLAN §22) creates by screening bilateral
descending-neuron candidates — never reselected against Pong score (§22, §54).

Anti-cheating API boundary (PLAN §24): :meth:`SteeringDecoder.update` accepts
``spike_counts`` and ``dt`` ONLY — never ball_y, paddle_y, ball_vy, or any
game state. Identical for both flies; Fly B's mirroring lives in the
observation transform, not here (PLAN §35). Sign convention: positive action
= steer right (``signed = rate_right - rate_left``).

``decoder_neurons.json`` schema (written by Stage 6)::

    {
      "left_population":  [<node_index>, ...],
      "right_population": [<node_index>, ...],
      "center_bias":      <float, Hz, from center-target calibration>,
      "response_scale":   <float, Hz > 0, from calibration>,
      "smoothing_tau_ms": <float, §23 100-200 ms timescale>
    }

Rate semantics (PLAN §23): each side keeps an exponentially decaying
population firing-rate estimate, updated per outer tick::

    rate_s(t) = decay * rate_s(t-1) + (1 - decay) * instantaneous_s
    decay     = exp(-dt_ms / smoothing_tau_ms)
    instantaneous_s = mean(counts[population_s]) * 1000 / dt_ms   # Hz

(The ``(1 - decay)`` normalization makes the estimate converge to the true
mean rate in Hz; the §23 ``new_spike_contribution`` term is thereby fixed and
documented.) Population rate is the MEAN over the population's neurons, so
``center_bias`` / ``response_scale`` stay in Hz regardless of population size.
``dt`` is in milliseconds, matching the PLAN §14 outer tick (20 ms).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from flypong.config import repo_root

__all__ = ["SteeringDecoder", "DECODER_NEURONS_FILENAME"]

#: Canonical file written by Stage 6 (scripts/calibrate_decoder.py).
DECODER_NEURONS_FILENAME = "decoder_neurons.json"

_REQUIRED_KEYS = (
    "left_population",
    "right_population",
    "center_bias",
    "response_scale",
    "smoothing_tau_ms",
)


class SteeringDecoder:
    """Fixed bilateral rate decoder: spike counts in, signed action out.

    Parameters
    ----------
    left_indices / right_indices:
        Node indices of the left/right output populations (e.g. bilateral
        DNa02), loaded from ``decoder_neurons.json`` (Stage 6).
    center_bias:
        Hz; subtracted from ``rate_right - rate_left`` before normalization
        (estimated from centered-target calibration, PLAN §23).
    response_scale:
        Hz > 0; divides the bias-corrected signed rate (PLAN §23).
    smoothing_tau_ms:
        Exponential smoothing timescale in ms (PLAN §23: 100-200 ms).
    n_neurons:
        Optional; when given, population indices are validated against it.
    """

    def __init__(
        self,
        left_indices,
        right_indices,
        center_bias: float = 0.0,
        response_scale: float = 1.0,
        smoothing_tau_ms: float = 150.0,
        n_neurons: int | None = None,
    ):
        self.left_indices = np.asarray(left_indices, dtype=np.int64).ravel()
        self.right_indices = np.asarray(right_indices, dtype=np.int64).ravel()
        if self.left_indices.size == 0 or self.right_indices.size == 0:
            raise ValueError("left and right populations must be non-empty")
        for name, idx in (
            ("left_population", self.left_indices),
            ("right_population", self.right_indices),
        ):
            if idx.size and (idx.min() < 0):
                raise ValueError(f"{name} contains a negative node index")
            if n_neurons is not None and idx.size and int(idx.max()) >= n_neurons:
                raise ValueError(
                    f"{name} node index {int(idx.max())} out of range "
                    f"[0, {n_neurons})"
                )
        self.center_bias = float(center_bias)
        self.response_scale = float(response_scale)
        self.smoothing_tau_ms = float(smoothing_tau_ms)
        if self.response_scale <= 0:
            raise ValueError(
                f"response_scale must be > 0, got {self.response_scale}"
            )
        if self.smoothing_tau_ms <= 0:
            raise ValueError(
                f"smoothing_tau_ms must be > 0, got {self.smoothing_tau_ms}"
            )
        self._rate_left = 0.0
        self._rate_right = 0.0

    # -- core update (the §24 API boundary: spike counts and dt ONLY) -------

    def update(self, spike_counts, dt) -> float:
        """Decode one signed action from neural activity alone.

        Parameters
        ----------
        spike_counts:
            Per-neuron spike counts for the current outer tick (the int32[N]
            array returned by :meth:`BrainState.advance`).
        dt:
            Duration of the outer tick in MILLISECONDS (PLAN §14: 20 ms).

        Returns
        -------
        float
            ``tanh((rate_right - rate_left - center_bias) / response_scale)``
            in [-1, 1]; positive = steer right.
        """
        dt = float(dt)
        if not dt > 0:
            raise ValueError(f"dt must be > 0 ms, got {dt!r}")
        counts = np.asarray(spike_counts)
        if counts.ndim != 1:
            raise ValueError("spike_counts must be a 1-D array")

        inst_left = self._instantaneous_rate(counts, self.left_indices, dt)
        inst_right = self._instantaneous_rate(counts, self.right_indices, dt)

        decay = math.exp(-dt / self.smoothing_tau_ms)
        self._rate_left = decay * self._rate_left + (1.0 - decay) * inst_left
        self._rate_right = (
            decay * self._rate_right + (1.0 - decay) * inst_right
        )

        signed = self._rate_right - self._rate_left
        corrected = signed - self.center_bias
        return math.tanh(corrected / self.response_scale)

    def reset(self) -> None:
        """Zero the smoothed rate estimates (fresh brain / new point)."""
        self._rate_left = 0.0
        self._rate_right = 0.0

    # -- introspection -------------------------------------------------------

    @property
    def rate_left(self) -> float:
        """Current smoothed left-population rate (Hz)."""
        return self._rate_left

    @property
    def rate_right(self) -> float:
        """Current smoothed right-population rate (Hz)."""
        return self._rate_right

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the ``decoder_neurons.json`` schema."""
        return {
            "left_population": self.left_indices.tolist(),
            "right_population": self.right_indices.tolist(),
            "center_bias": self.center_bias,
            "response_scale": self.response_scale,
            "smoothing_tau_ms": self.smoothing_tau_ms,
        }

    # -- loading -------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path, n_neurons: int | None = None) -> "SteeringDecoder":
        """Load a decoder from a ``decoder_neurons.json`` file."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"decoder neuron file not found: {path} — it is created by "
                "Stage 6 (scripts/calibrate_decoder.py, PLAN §22); until then "
                "construct SteeringDecoder from explicit populations"
            )
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_mapping(data, n_neurons=n_neurons, source=path)

    @classmethod
    def from_config(
        cls,
        processed_dir: str | Path | None = None,
        n_neurons: int | None = None,
    ) -> "SteeringDecoder":
        """Load from ``<processed_dir>/decoder_neurons.json``.

        Defaults to ``<repo>/data/processed``. Raises a clear
        :class:`FileNotFoundError` until Stage 6 creates the file.
        """
        directory = (
            Path(processed_dir)
            if processed_dir is not None
            else repo_root() / "data" / "processed"
        )
        return cls.load(
            directory / DECODER_NEURONS_FILENAME, n_neurons=n_neurons
        )

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
        n_neurons: int | None = None,
        source: Any = None,
    ) -> "SteeringDecoder":
        """Build from a parsed JSON mapping (validates the schema)."""
        where = f" (in {source})" if source is not None else ""
        if not isinstance(data, Mapping):
            raise ValueError(f"decoder_neurons.json must be a JSON object{where}")
        missing = [k for k in _REQUIRED_KEYS if k not in data]
        if missing:
            raise ValueError(
                "decoder_neurons.json is missing required key(s): "
                + ", ".join(missing)
                + where
            )
        return cls(
            left_indices=data["left_population"],
            right_indices=data["right_population"],
            center_bias=float(data["center_bias"]),
            response_scale=float(data["response_scale"]),
            smoothing_tau_ms=float(data["smoothing_tau_ms"]),
            n_neurons=n_neurons,
        )

    # -- helpers -------------------------------------------------------------

    @staticmethod
    def _instantaneous_rate(counts: np.ndarray, indices: np.ndarray, dt: float) -> float:
        """Mean per-neuron firing rate over a population, in Hz."""
        if indices.size == 0:
            return 0.0
        if int(indices.max()) >= counts.shape[0]:
            raise ValueError(
                "decoder population index "
                f"{int(indices.max())} out of range for spike_counts of "
                f"length {counts.shape[0]}"
            )
        total = float(counts[indices].sum())
        return total * (1000.0 / dt) / float(indices.size)
