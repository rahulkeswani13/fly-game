"""Egocentric observation rendering (Stage 4; PLAN §15–16, §35).

Each fly sees only a small egocentric visual field centered on its own paddle:
a black field plus one bright Gaussian target (PLAN §15). This module is
**pure**: it never reads Pong state. The runtime computes the error from
ball/paddle (PLAN §30/§36 boundary), normalizes it, and passes *only that
number* in — which keeps everything under ``flypong/vision`` Pong-free
(PLAN §24 anti-cheating boundary).

Frozen conventions
------------------
* Raw error (computed by the runtime): ``ball_y - paddle_y`` for Fly A and its
  negation for Fly B (PLAN §16, §35). Normalized with :func:`normalize_error`
  per PLAN §16: ``e = clip(error / view_span, -1, 1)`` with the frozen
  ``view_span: 0.75`` from ``config/vision.yaml``.
* ``e > 0`` means the target sits on the **right** side of the fly's visual
  field (image column grows rightward), ``e == 0`` is straight ahead, ``e < 0``
  is the left side. After the frozen retinal mapping (``retina.py``), right-side
  photoreceptors then dominate the drive and the fixed decoder steers toward
  the target.
* Fly B's mirroring lives in the observation transform (PLAN §35):
  :func:`mirror_error` negates the error and ``render_egocentric_view(...,
  mirrored=True)`` flips the visual field horizontally, so both flies run the
  identical downstream pipeline (same brain model, same mapping, same decoder;
  different view — PLAN §35). The identity
  ``render_egocentric_view(-e, mirrored=True) == render_egocentric_view(e)``
  holds exactly (bitwise).
* 1D vs 2D (PLAN §16): the image is 2D (128x64) but in V0/V1 only the
  horizontal axis carries signal — the target's vertical position is pinned to
  the image center row. The vertical dimension exists so later stages can move
  the target vertically without changing any interface; the retinal sampler
  (``retina.py``) reads only a small band around the center row.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from flypong import config as _config

__all__ = [
    "mirror_error",
    "normalize_error",
    "render_egocentric_view",
]


def _vision_values(config: Mapping[str, Any] | None) -> tuple[int, int, float]:
    """Resolve (image_width, image_height, target_sigma_px) from config.

    Falls back to the frozen PLAN §18 example values when ``config`` is None
    or a key is missing (the shipped ``config/vision.yaml`` pins all three).
    """
    cfg = config if config is not None else _config.load_yaml("vision")
    width = int(cfg.get("image_width", 128))
    height = int(cfg.get("image_height", 64))
    sigma = float(cfg.get("target_sigma_px", 3.0))
    if width < 1 or height < 1:
        raise ValueError(f"image dimensions must be >= 1, got {width}x{height}")
    if sigma <= 0.0:
        raise ValueError(f"target_sigma_px must be > 0, got {sigma}")
    return width, height, sigma


def mirror_error(error: float) -> float:
    """Negate the normalized error (Fly B's mirror, PLAN §35).

    ``e > 0`` is "target on the right of the visual field"; the mirrored fly
    must see it on the left, hence the sign flip. Combined with the horizontal
    flip in :func:`render_egocentric_view` this makes
    ``render(-e, mirrored=True)`` identical to ``render(e)``.
    """
    return -float(error)


def normalize_error(raw_error: float, view_span: float | None = None) -> float:
    """Normalize a raw Pong error to the visual-field coordinate (PLAN §16).

    ``e = clip(error / view_span, -1, 1)`` with the frozen ``view_span``
    (0.75) from ``config/vision.yaml``. This is the runtime-boundary helper:
    Pong code computes the raw error and calls this before handing the value
    to :func:`render_egocentric_view` / ``Retina.encode``.
    """
    if view_span is None:
        view_span = float(_config.load_yaml("vision")["view_span"])
    view_span = float(view_span)
    if view_span <= 0.0:
        raise ValueError(f"view_span must be > 0, got {view_span}")
    return float(np.clip(float(raw_error) / view_span, -1.0, 1.0))


def render_egocentric_view(
    error: float,
    mirrored: bool = False,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Render one fly's egocentric visual field as a small grayscale image.

    Pure function of the normalized error and the visual config (PLAN §16):
    a black 128x64 field with a single bright Gaussian target (peak 255,
    background 0, ``target_sigma_px`` width) at horizontal position

        x_px = (e + 1) / 2 * (image_width - 1),   vertical center,

    where ``e`` is the normalized error (optionally mirrored). The result is
    deterministic; no randomness anywhere.

    Parameters
    ----------
    error:
        Normalized error ``e`` in [-1, 1] (values outside are clipped).
        ``e > 0`` = target on the right of the fly's visual field.
    mirrored:
        Fly B's mirror (PLAN §35): flips the visual field horizontally
        (``mirror_error``), so ``render(-e, mirrored=True) == render(e)``.
    config:
        Optional mapping with ``image_width`` / ``image_height`` /
        ``target_sigma_px``; defaults to ``config/vision.yaml``.

    Returns
    -------
    np.ndarray
        ``(image_height, image_width)`` uint8 grayscale image.
    """
    width, height, sigma = _vision_values(config)
    e = mirror_error(error) if mirrored else float(error)
    e = float(np.clip(e, -1.0, 1.0))

    center_x = (e + 1.0) * 0.5 * (width - 1)
    center_y = (height - 1) / 2.0  # vertical center row (unused signal in V0/V1)

    xs = np.arange(width, dtype=np.float64)[None, :]
    ys = np.arange(height, dtype=np.float64)[:, None]
    d2 = (xs - center_x) ** 2 + (ys - center_y) ** 2
    gaussian = np.exp(-d2 / (2.0 * sigma * sigma))
    # Normalize so the brightest pixel is exactly the 255 peak even when the
    # continuous center falls between pixels (e.g. e == 0 on an even width).
    peak = gaussian.max()
    if peak > 0.0:
        gaussian = gaussian / peak
    return np.rint(255.0 * gaussian).astype(np.uint8)
