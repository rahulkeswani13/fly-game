"""Visual calibration battery, run before any closed-loop Pong (Stage 4; PLAN §19).

Generates the fixed stimulus battery A-H as sequences of normalized errors —
pure visual schedules, no Pong state anywhere:

    A  black field (target absent)
    B  centered target, held >= 2 s
    C  target far to side 1 (e = -1), held >= 2 s
    D  target far to side 2 (e = +1), held >= 2 s
    E  sweep side 1 -> side 2
    F  sweep side 2 -> side 1
    G  moving target with a sudden direction reversal mid-recording
    H  onset/offset control (target appears and disappears without drifting)

Stage 5 wires these schedules into the graph recording (optic-lobe sample,
descending-neuron activity, spike counts); the purpose here and there is to
answer: does target location produce reproducible downstream differences,
with *sustained* (not purely transient) lateral responses (PLAN §19)?
Parameters may be tuned only against this battery, never against match wins
(PLAN §18, §55).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["calibration_battery", "render_battery_frames"]

#: Outer tick (PLAN §14): 20 ms per step.
TICK_MS = 20.0


def calibration_battery(
    config: Mapping[str, Any] | None = None,
    n_hold: int = 150,
) -> list[dict[str, Any]]:
    """Build the fixed A-H stimulus schedules (PLAN §19).

    Each schedule is ``{"label", "errors", "tick_ms"}`` where ``errors`` is a
    list with one entry per 20 ms tick: a float normalized error in [-1, 1]
    (``None`` = black field, target absent). Deterministic; no randomness.

    Durations: held stimuli last ``n_hold`` ticks (default 150 = 3 s >= the
    2 s minimum); sweeps take 100 ticks (2 s) each way; the reversal stimulus
    moves for 60 ticks, reverses, and moves back (interpreted as the "sudden
    direction reversal mid-recording" case); onset/offset holds the target
    still and toggles it. ``n_hold`` is a §19/§55 calibration lever (shot-noise
    control for longer holds) — the default keeps the frozen battery exactly.
    """
    del config  # schedules are fixed; durations/ticks are not tuned
    n_hold = int(n_hold)
    n_sweep = 100  # 2 s sweep
    n_move = 60
    n_half = 50    # 1 s phases for onset/offset

    def held(error: float | None) -> list[float | None]:
        return [error] * n_hold

    def sweep(a: float, b: float) -> list[float]:
        return [a + (b - a) * i / (n_sweep - 1) for i in range(n_sweep)]

    battery = [
        {"label": "A_black_field", "errors": held(None)},
        {"label": "B_centered", "errors": held(0.0)},
        {"label": "C_side1_held", "errors": held(-1.0)},
        {"label": "D_side2_held", "errors": held(+1.0)},
        {"label": "E_sweep_1_to_2", "errors": sweep(-1.0, +1.0)},
        {"label": "F_sweep_2_to_1", "errors": sweep(+1.0, -1.0)},
        {
            "label": "G_reversal_mid_recording",
            "errors": sweep(-1.0, +1.0)[:n_move] + sweep(+1.0, -1.0)[:n_move],
        },
        {
            "label": "H_onset_offset",
            "errors": [None] * n_half + held(+0.5)[:n_half] + [None] * n_half,
        },
    ]
    for schedule in battery:
        schedule["tick_ms"] = TICK_MS
    return battery


def render_battery_frames(
    battery: list[dict[str, Any]] | None = None,
    *,
    config: Mapping[str, Any] | None = None,
):
    """Materialize the battery as rendered images (diagnostics/Spot checks).

    Yields ``(label, tick_index, error, image_or_None)``; the black-field
    ticks yield ``None`` for the image (all-zero drive). This is a helper for
    Stage 5's recording run and for eyeballing the stimuli; the closed loop
    never uses it.
    """
    from flypong.vision.observation import render_egocentric_view

    if battery is None:
        battery = calibration_battery()
    for schedule in battery:
        for i, error in enumerate(schedule["errors"]):
            if error is None:
                yield schedule["label"], i, None, None
            else:
                img = render_egocentric_view(error, mirrored=False, config=config)
                yield schedule["label"], i, float(error), img
