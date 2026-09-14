"""Visual pathway: egocentric observation, retinal encoding, calibration.

Implements PLAN §15–19: simplified egocentric views centered on each paddle
(:mod:`flypong.vision.observation`), the frozen retinotopic mapping onto
MaleCNS photoreceptors adapted from WING (:mod:`flypong.vision.retina`,
PLAN §17 Option A), the input low-pass filter (PLAN §18), and the fixed
visual calibration battery (:mod:`flypong.vision.calibration`, PLAN §19).

Nothing in this package reads Pong state: the runtime computes the normalized
error and passes it in (PLAN §24 boundary).
"""

from flypong.vision.calibration import calibration_battery, render_battery_frames
from flypong.vision.observation import (
    mirror_error,
    normalize_error,
    render_egocentric_view,
)
from flypong.vision.retina import (
    Retina,
    build_visual_input_map,
    infer_column_votes,
)

__all__ = [
    "Retina",
    "build_visual_input_map",
    "calibration_battery",
    "infer_column_votes",
    "mirror_error",
    "normalize_error",
    "render_battery_frames",
    "render_egocentric_view",
]
