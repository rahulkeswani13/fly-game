"""Local Pygame rendering helpers for the replay view (Stage 10; PLAN §41–44, §63).

This module is a **pure drawing library**: every function paints onto a
caller-supplied :class:`pygame.Surface` and contains no game logic, no
physics, no neural code, and no Pong-state math beyond the documented
world-to-pixel scaling (PLAN §45: the renderer consumes the run log and
never influences the simulation). It is imported only by
:mod:`flypong.runtime.replay` and the replay CLI; the Pong env/physics stay
pygame-free (PLAN §24/§26).

World-to-pixel transform (the single source used by both drawing and the
replay exactness tests, PLAN §56.12)
------------------------------------
``court`` is ``(x_min, x_max, y_min, y_max)`` (PLAN §26 normalized court).
For a pixel rect ``r`` (``pygame.Rect``), pixel coordinates are::

    px = r.left + (x - x_min) / (x_max - x_min) * (r.w - 1)
    py = r.top  + (y_max - y)  / (y_max - y_min) * (r.h - 1)

i.e. world ``+y`` is up, world corners land exactly on the inclusive pixel
corners ``r.left .. r.right - 1`` / ``r.top .. r.bottom - 1``.
:func:`world_to_pixel` returns floats; the draw helpers round to pixels.

Layout (PLAN §42, §63): title row (``FLY A  a — b  FLY B``), court, an
optional raster band, and a bottom strip with per-fly eye views, L/R output
rates and signed commands, plus the caption
"MaleCNS connectome · fixed dynamics · no training". :func:`compute_layout`
returns the rects so the replay window and tests share one layout.

Headless-safe: nothing here opens a display; all functions work on plain
surfaces (the replay module drives ``SDL_VIDEODRIVER=dummy`` for offline
frame dumps).

Color contract used by the replay-exactness tests: the ball is the ONLY
pure-white ``(255, 255, 255)`` sprite inside the court rect; paddle A/B use
their own unique :data:`PADDLE_A_COLOR` / :data:`PADDLE_B_COLOR`.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pygame

__all__ = [
    "BACKGROUND",
    "COURT_LINE",
    "TEXT",
    "PADDLE_A_COLOR",
    "PADDLE_B_COLOR",
    "BALL_COLOR",
    "EYE_BORDER",
    "RASTER_COLOR",
    "CAPTION_TEXT",
    "DEFAULT_WINDOW_SIZE",
    "CAPTION",
    "world_to_pixel",
    "compute_layout",
    "draw_court",
    "draw_paddle",
    "draw_ball",
    "draw_title",
    "draw_text",
    "draw_eye_view",
    "draw_rates",
    "draw_command",
    "draw_raster_strip",
    "draw_caption",
]

# ----------------------------------------------------------------------
# Palette (see module docstring: ball is the only pure white court sprite)
# ----------------------------------------------------------------------

BACKGROUND = (14, 16, 20)
COURT_LINE = (104, 110, 124)
TEXT = (205, 210, 220)
PADDLE_A_COLOR = (80, 220, 120)    # fly A (left) — unique color
PADDLE_B_COLOR = (240, 160, 60)    # fly B (right) — unique color
BALL_COLOR = (255, 255, 255)       # pure white — unique in the court rect
EYE_BORDER = (70, 76, 90)
RASTER_COLOR = (110, 235, 130)
CAPTION_TEXT = (150, 156, 170)

#: Default replay window size (title + court + raster band + bottom strip).
DEFAULT_WINDOW_SIZE = (960, 640)

#: Frozen spectator caption (PLAN §63).
CAPTION = "MaleCNS connectome · fixed dynamics · no training"

_FONT_CACHE: dict[int, pygame.font.Font] = {}


def _font(size: int) -> pygame.font.Font:
    """Builtin-bundled font (deterministic, no system-font dependency)."""
    f = _FONT_CACHE.get(size)
    if f is None:
        if not pygame.font.get_init():
            pygame.font.init()
        f = pygame.font.Font(None, size)
        _FONT_CACHE[size] = f
    return f


# ----------------------------------------------------------------------
# World-to-pixel transform
# ----------------------------------------------------------------------


def world_to_pixel(
    x: float,
    y: float,
    court: tuple[float, float, float, float],
    rect: pygame.Rect,
) -> tuple[float, float]:
    """Map world ``(x, y)`` to pixel coordinates on ``rect`` (see docstring).

    Returns floats; callers round for drawing. ``court`` is
    ``(x_min, x_max, y_min, y_max)``; world ``+y`` maps to screen up.
    """
    x_min, x_max, y_min, y_max = (float(v) for v in court)
    if not (x_max > x_min and y_max > y_min):
        raise ValueError(f"court must be (x_min, x_max, y_min, y_max) with max > min: {court!r}")
    px = rect.left + (float(x) - x_min) / (x_max - x_min) * (rect.w - 1)
    py = rect.top + (y_max - float(y)) / (y_max - y_min) * (rect.h - 1)
    return px, py


def _x_span(
    x0: float,
    x1: float,
    court: tuple[float, float, float, float],
    rect: pygame.Rect,
) -> tuple[int, int]:
    """Inclusive pixel column span [left, right] of a world x-interval."""
    pa, _ = world_to_pixel(x0, 0.0, court, rect)
    pb, _ = world_to_pixel(x1, 0.0, court, rect)
    return int(round(pa)), int(round(pb))


def _y_span(
    y0: float,
    y1: float,
    court: tuple[float, float, float, float],
    rect: pygame.Rect,
) -> tuple[int, int]:
    """Inclusive pixel row span [top, bottom] of a world y-interval."""
    _, ta = world_to_pixel(0.0, y1, court, rect)  # upper world y -> smaller row
    _, tb = world_to_pixel(0.0, y0, court, rect)
    return int(round(ta)), int(round(tb))


# ----------------------------------------------------------------------
# Layout (PLAN §42 title/court/bottom strip, §63 caption)
# ----------------------------------------------------------------------


def compute_layout(width: int, height: int) -> dict[str, pygame.Rect]:
    """Compute the spectator-layout rects for a ``width x height`` window.

    Keys: ``title``, ``court``, ``raster`` (optional band; blank when the run
    has no sampled activity), ``eye_a``/``eye_b``, ``rates_a``/``rates_b``,
    ``cmd_a``/``cmd_b``, ``caption``.
    """
    width = int(width)
    height = int(height)
    if width < 320 or height < 240:
        raise ValueError(f"window too small for the spectator layout: {width}x{height}")

    margin = 16
    title_h = 42
    caption_h = 24
    raster_h = 56
    eye_h = 88
    strip_h = eye_h + 22 + 22 + 8  # eye view + rates row + command row + padding

    title = pygame.Rect(0, 0, width, title_h)
    caption = pygame.Rect(0, height - caption_h, width, caption_h)

    court_top = title_h + 4
    court = pygame.Rect(
        margin,
        court_top,
        width - 2 * margin,
        height - court_top - raster_h - strip_h - caption_h - 18,
    )

    raster = pygame.Rect(court.left, court.bottom + 8, court.w, raster_h)
    strip_top = raster.bottom + 8

    eye_w = min(240, court.w // 4)
    eye_a = pygame.Rect(court.left, strip_top, eye_w, eye_h)
    eye_b = pygame.Rect(court.right - eye_w, strip_top, eye_w, eye_h)

    mid_left = eye_a.right + 12
    mid_right = eye_b.left - 12
    col_w = max(120, (mid_right - mid_left) // 2 - 8)
    rates_a = pygame.Rect(mid_left, strip_top + 4, col_w, 22)
    cmd_a = pygame.Rect(mid_left, rates_a.bottom + 4, col_w, 22)
    rates_b = pygame.Rect(mid_right - col_w, strip_top + 4, col_w, 22)
    cmd_b = pygame.Rect(mid_right - col_w, rates_b.bottom + 4, col_w, 22)

    return {
        "title": title,
        "court": court,
        "raster": raster,
        "eye_a": eye_a,
        "eye_b": eye_b,
        "rates_a": rates_a,
        "rates_b": rates_b,
        "cmd_a": cmd_a,
        "cmd_b": cmd_b,
        "caption": caption,
    }


# ----------------------------------------------------------------------
# Drawing helpers (pure painting; no game logic)
# ----------------------------------------------------------------------


def draw_text(
    surface: pygame.Surface,
    text: str,
    rect: pygame.Rect,
    *,
    size: int = 20,
    color: tuple[int, int, int] = TEXT,
    align: str = "midleft",
) -> None:
    """Draw one line of text inside ``rect`` anchored at ``align``.

    ``align`` is any ``pygame.Rect`` anchor attribute (``midleft``,
    ``center``, ``midright``, ``topleft``, ...) applied to the rendered
    text against ``rect``.
    """
    rendered = _font(size).render(text, True, color)
    if not hasattr(rect, align):
        raise ValueError(f"unknown text anchor {align!r}")
    placed = rendered.get_rect(**{align: getattr(rect, align)})
    surface.blit(rendered, placed)


def draw_title(
    surface: pygame.Surface,
    rect: pygame.Rect,
    score_a: int,
    score_b: int,
) -> None:
    """Title row: ``FLY A   a — b   FLY B`` (PLAN §42)."""
    draw_text(surface, "FLY A", rect, size=28, align="midleft")
    draw_text(surface, f"{int(score_a)} — {int(score_b)}", rect, size=30, color=(225, 230, 240), align="center")
    draw_text(surface, "FLY B", rect, size=28, align="midright")


def draw_court(
    surface: pygame.Surface,
    rect: pygame.Rect,
    court: tuple[float, float, float, float],
) -> None:
    """Court border, center line and center circle (no gameplay meaning)."""
    pygame.draw.rect(surface, COURT_LINE, rect, 1)
    cx = rect.centerx
    pygame.draw.line(surface, COURT_LINE, (cx, rect.top + 1), (cx, rect.bottom - 2), 1)
    r = max(6, rect.h // 12)
    pygame.draw.circle(surface, COURT_LINE, (cx, rect.centery), r, 1)


def draw_paddle(
    surface: pygame.Surface,
    rect: pygame.Rect,
    court: tuple[float, float, float, float],
    paddle_x: float,
    paddle_y: float,
    paddle_width: float,
    paddle_height: float,
    color: tuple[int, int, int],
) -> None:
    """Draw one paddle from its world center and geometry."""
    left, right = _x_span(paddle_x - paddle_width / 2.0, paddle_x + paddle_width / 2.0, court, rect)
    top, bottom = _y_span(paddle_y - paddle_height / 2.0, paddle_y + paddle_height / 2.0, court, rect)
    body = pygame.Rect(left, top, max(2, right - left + 1), max(2, bottom - top + 1))
    pygame.draw.rect(surface, color, body)


def draw_ball(
    surface: pygame.Surface,
    rect: pygame.Rect,
    court: tuple[float, float, float, float],
    x: float,
    y: float,
    radius: float,
    color: tuple[int, int, int] = BALL_COLOR,
) -> None:
    """Draw the ball from its recorded world position and radius."""
    x_min, x_max, _y0, _y1 = (float(v) for v in court)
    px, py = world_to_pixel(x, y, court, rect)
    radius_px = max(2, int(round(float(radius) / (x_max - x_min) * (rect.w - 1))))
    pygame.draw.circle(surface, color, (int(round(px)), int(round(py))), radius_px)


def draw_eye_view(surface: pygame.Surface, rect: pygame.Rect, image: Any) -> None:
    """Blit a scaled egocentric eye view (128x64 uint8) into ``rect``.

    ``image`` is the exact :func:`~flypong.vision.observation.render_egocentric_view`
    output — the replay passes the recorded visual target through that same
    function, so this panel shows precisely the injected stimulus (PLAN §43).
    Grayscale is replicated to RGB and scaled; no other math.
    """
    img = np.asarray(image, dtype=np.uint8)
    if img.ndim == 2:
        rgb = np.repeat(img[:, :, np.newaxis], 3, axis=2)
    elif img.ndim == 3 and img.shape[2] == 3:
        rgb = img
    else:
        raise ValueError(f"eye view image must be (h, w) or (h, w, 3), got {img.shape}")
    h, w = rgb.shape[0], rgb.shape[1]
    small = pygame.image.frombuffer(rgb.tobytes(), (w, h), "RGB")
    scaled = pygame.transform.scale(small, (rect.w, rect.h))
    surface.blit(scaled, rect.topleft)
    pygame.draw.rect(surface, EYE_BORDER, rect, 1)


def draw_rates(
    surface: pygame.Surface,
    rect: pygame.Rect,
    label: str,
    left_rate: float,
    right_rate: float,
) -> None:
    """L/R output-rate readout, e.g. ``A L/R: 8.2 / 14.1 Hz`` (PLAN §42)."""
    draw_text(surface, f"{label} L/R: {float(left_rate):.1f} / {float(right_rate):.1f} Hz", rect)


def draw_command(surface: pygame.Surface, rect: pygame.Rect, label: str, command: float) -> None:
    """Signed steering command readout, e.g. ``A cmd: +0.31`` (PLAN §42)."""
    draw_text(surface, f"{label} cmd: {float(command):+.2f}", rect)


def draw_raster_strip(
    surface: pygame.Surface,
    rect: pygame.Rect,
    matrix: Any,
    *,
    vmax: float = 1.0,
) -> None:
    """Optional sampled-activity raster strip (PLAN §44).

    ``matrix`` is (neurons x time-bins), values in ``[0, vmax]``; rows are
    neurons, columns the display window. Only indexing/scaling — no math.
    """
    data = np.asarray(matrix, dtype=np.float32)
    if data.ndim != 2 or data.size == 0:
        pygame.draw.rect(surface, EYE_BORDER, rect, 1)
        return
    n_rows, n_cols = data.shape
    vmax = float(vmax) if vmax > 0 else 1.0
    cell_w = max(1, rect.w // n_cols)
    cell_h = max(1, rect.h // n_rows)
    origin_x = rect.left
    origin_y = rect.top
    for r in range(min(n_rows, rect.h // cell_h)):
        row = data[r]
        for c in range(min(n_cols, rect.w // cell_w)):
            v = float(row[c]) / vmax
            if v <= 0.04:
                continue
            v = min(v, 1.0)
            shade = (
                int(RASTER_COLOR[0] * (0.35 + 0.65 * v)),
                RASTER_COLOR[1],
                int(RASTER_COLOR[2] * (0.35 + 0.65 * v)),
            )
            pygame.draw.rect(
                surface,
                shade,
                pygame.Rect(origin_x + c * cell_w, origin_y + r * cell_h, cell_w, cell_h),
            )
    pygame.draw.rect(surface, EYE_BORDER, rect, 1)


def draw_caption(surface: pygame.Surface, rect: pygame.Rect) -> None:
    """Frozen spectator caption (PLAN §63)."""
    draw_text(surface, CAPTION, rect, size=18, color=CAPTION_TEXT, align="center")


# ----------------------------------------------------------------------
# Convenience: whole bottom strip from tick values (kept logic-free — the
# replay module extracts the tick values; this only paints them).
# ----------------------------------------------------------------------


def draw_bottom_strip(
    surface: pygame.Surface,
    layout: Mapping[str, pygame.Rect],
    *,
    eye_image_a: Any,
    eye_image_b: Any,
    rates_a: Sequence[float],
    rates_b: Sequence[float],
    cmd_a: float,
    cmd_b: float,
    raster: Any | None = None,
) -> None:
    """Paint the §42 bottom strip (eye views, L/R rates, commands, raster)."""
    draw_eye_view(surface, layout["eye_a"], eye_image_a)
    draw_eye_view(surface, layout["eye_b"], eye_image_b)
    draw_rates(surface, layout["rates_a"], "A", rates_a[0], rates_a[1])
    draw_rates(surface, layout["rates_b"], "B", rates_b[0], rates_b[1])
    draw_command(surface, layout["cmd_a"], "A", cmd_a)
    draw_command(surface, layout["cmd_b"], "B", cmd_b)
    if raster is not None:
        draw_raster_strip(surface, layout["raster"], raster)
