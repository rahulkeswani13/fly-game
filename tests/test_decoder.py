"""Stage 3 decoder API tests (PLAN §56.8, §56.9).

Covers, per the Stage 3 task:
  * §56.9 API-leakage test: SteeringDecoder.update's signature contains no
    Pong-state parameter names (ball|paddle|pong|game|score|target|error)
  * §56.8 sign test with a synthetic decoder_neurons.json: left-population
    firing -> one action sign, right-population firing -> the opposite
  * rate smoothing converges to the true population rate (§23)
  * center-bias subtraction and reset() behave (§23, §22)

The real decoder_neurons.json is created by Stage 6 (scripts/
calibrate_decoder.py); these tests use synthetic JSON files only.
"""

from __future__ import annotations

import inspect
import json
import re

import numpy as np
import pytest

from flypong.brain.decoder import SteeringDecoder

#: §56.9 forbidden parameter-name fragments (case-insensitive).
FORBIDDEN = re.compile(r"ball|paddle|pong|game|score|target|error", re.IGNORECASE)

LEFT = [10, 11, 12, 13]
RIGHT = [50, 51, 52, 53]
N_NEURONS = 100


def decoder_json(
    tmp_path,
    center_bias: float = 0.0,
    response_scale: float = 300.0,
    smoothing_tau_ms: float = 150.0,
):
    payload = {
        "left_population": LEFT,
        "right_population": RIGHT,
        "center_bias": center_bias,
        "response_scale": response_scale,
        "smoothing_tau_ms": smoothing_tau_ms,
    }
    path = tmp_path / "decoder_neurons.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def counts_with(indices, spikes_per_neuron: int = 3, n: int = N_NEURONS):
    counts = np.zeros(n, dtype=np.int32)
    counts[indices] = spikes_per_neuron
    return counts


# ------------------------------------------------------------ §56.9 leakage


def test_update_signature_has_no_pong_state():
    """The §24 API boundary: update(spike_counts, dt) — nothing else, and no
    parameter name matching any Pong-state fragment (§56.9)."""
    params = list(inspect.signature(SteeringDecoder.update).parameters)
    assert params == ["self", "spike_counts", "dt"]
    for name in params:
        assert FORBIDDEN.search(name) is None, f"leaky parameter name: {name}"
    # Constructor must not smuggle game state in either.
    for name in inspect.signature(SteeringDecoder.__init__).parameters:
        assert FORBIDDEN.search(name) is None, f"leaky parameter name: {name}"


# ------------------------------------------------------------- §56.8 signs


def test_left_firing_negative_right_firing_positive(tmp_path):
    dec = SteeringDecoder.load(decoder_json(tmp_path))
    action_left = dec.update(counts_with(LEFT), 20.0)
    assert action_left < 0.0

    dec = SteeringDecoder.load(decoder_json(tmp_path))
    action_right = dec.update(counts_with(RIGHT), 20.0)
    assert action_right > 0.0


def test_signs_mirror_for_equal_rates(tmp_path):
    """Equal left/right firing cancels exactly (with zero center bias)."""
    dec = SteeringDecoder.load(decoder_json(tmp_path))
    counts = counts_with(LEFT) + counts_with(RIGHT)
    for _ in range(20):
        action = dec.update(counts, 20.0)
    assert action == 0.0


# --------------------------------------------------------- §23 smoothing


def test_smoothing_converges_to_true_rate(tmp_path):
    dec = SteeringDecoder.load(decoder_json(tmp_path))
    counts_right = counts_with(RIGHT)
    actions = [dec.update(counts_right, 20.0) for _ in range(200)]

    # Monotonically approaching the fixed point from below in magnitude.
    mags = [abs(a) for a in actions]
    assert all(b >= a - 1e-12 for a, b in zip(mags, mags[1:]))

    # Fixed point: rate -> 150 Hz, action -> tanh(150 / 300) = tanh(0.5).
    expected = float(np.tanh(150.0 / 300.0))
    assert dec.rate_right == pytest.approx(150.0, abs=1e-6)
    assert dec.rate_left == 0.0
    assert actions[-1] == pytest.approx(expected, abs=1e-6)


def test_center_bias_subtraction(tmp_path):
    """A center bias equal to the steady right-side rate nulls the action."""
    tau = 150.0
    dec = SteeringDecoder.load(
        decoder_json(tmp_path, center_bias=150.0, response_scale=300.0)
    )
    for _ in range(300):
        action = dec.update(counts_with(RIGHT), 20.0)
    # rate_right -> 150 Hz; corrected = 150 - 150 = 0 -> action -> 0.
    assert action == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------ reset (§22/37)


def test_reset_restores_fresh_state(tmp_path):
    fresh = SteeringDecoder.load(decoder_json(tmp_path))
    driven = SteeringDecoder.load(decoder_json(tmp_path))
    for _ in range(10):
        driven.update(counts_with(RIGHT), 20.0)
    assert driven.rate_right > 0.0
    driven.reset()
    assert driven.rate_right == 0.0 and driven.rate_left == 0.0
    # Post-reset first update matches a fresh decoder's bit for bit.
    a = driven.update(counts_with(LEFT), 20.0)
    b = fresh.update(counts_with(LEFT), 20.0)
    assert a == b


# ------------------------------------------------------- loading / errors


def test_load_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="Stage 6"):
        SteeringDecoder.load(tmp_path / "decoder_neurons.json")
    with pytest.raises(FileNotFoundError, match="Stage 6"):
        SteeringDecoder.from_config(processed_dir=tmp_path)


def test_load_validates_schema(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"left_population": LEFT}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required key"):
        SteeringDecoder.load(bad)

    dec = SteeringDecoder.load(
        decoder_json(tmp_path), n_neurons=N_NEURONS
    )
    assert dec.left_indices.tolist() == LEFT
    with pytest.raises(ValueError, match="out of range"):
        SteeringDecoder.load(decoder_json(tmp_path), n_neurons=20)


def test_update_validates_dt(tmp_path):
    dec = SteeringDecoder.load(decoder_json(tmp_path))
    with pytest.raises(ValueError, match="dt must be > 0"):
        dec.update(counts_with(LEFT), 0.0)
    with pytest.raises(ValueError, match="dt must be > 0"):
        dec.update(counts_with(LEFT), -5.0)
