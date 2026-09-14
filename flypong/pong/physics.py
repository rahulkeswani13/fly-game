"""Pong physics primitives (Stage 8; PLAN §26–28).

Pure, stateless, deterministic geometry and integration helpers for the Pong
environment. Every constant (court bounds, paddle geometry, ball radius,
impact gain, speed clamp) is injected by the caller — this module contains no
magic numbers, no randomness, and no pygame import (the physics stay
independent of any renderer; PLAN §26, §45).

Conventions
-----------
- Normalized court coordinates (PLAN §26): ``x`` in
  ``[court_x_min, court_x_max]``, ``y`` in ``[court_y_min, court_y_max]``;
  frozen defaults ``[-1, 1]`` / ``[-0.75, 0.75]`` live in ``config/pong.yaml``.
- Paddle A is the left paddle, paddle B the right paddle (PLAN §47 field
  names ``paddle_a_y`` / ``paddle_b_y``).
- ``+y`` points toward the top wall, ``+x`` toward the right side.
- Integration is semi-implicit Euler with the caller's ``dt``: velocity is
  held constant between collision events (no forces act on the ball), so the
  velocity-first update degenerates to linear motion.
- Determinism (PLAN §28): no random bounce noise anywhere in this module. The
  only stochastic element of the game is the seeded serve draw in
  :mod:`flypong.pong.env`.

Collision model (frozen, PLAN §27–28)
-------------------------------------
- Top/bottom walls: invert ``vy`` and clamp the ball center back inside the
  court (offset by ``ball_radius``).
- Paddle: contact is detected when the ball center *crosses the paddle face
  plane* ``paddle_x ± (paddle_width / 2 + ball_radius)`` while moving into the
  paddle and ``|ball_y - paddle_y| <= paddle_height / 2 + ball_radius`` (the
  paddle face plus the ball radius — i.e. first contact of the two bodies).
  On contact the horizontal velocity is inverted with magnitude preserved
  (no per-hit speed-up, PLAN §27) and a deterministic impact-location term is
  added: ``ball_vy += impact_gain * impact`` with
  ``impact = (ball_y - paddle_y) / (paddle_height / 2)``. The caller (env)
  re-clamps ``|vy|`` to a sane maximum via :func:`deflect_vy`.
- Scoring: the ball is "fully past" an edge when its center is beyond the
  court edge by more than ``ball_radius`` (the whole ball is outside).
"""

from __future__ import annotations

__all__ = [
    "clamp",
    "clamp_paddle_y",
    "paddle_face_plane",
    "integrate_ball",
    "wall_bounce",
    "crossing_fraction",
    "paddle_impact",
    "in_paddle_reach",
    "deflect_vy",
    "fully_past_left",
    "fully_past_right",
]


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp ``value`` into the closed interval ``[lo, hi]``.

    Raises
    ------
    ValueError
        If ``lo > hi`` (an inverted interval is always a caller bug).
    """
    if lo > hi:
        raise ValueError(f"clamp interval inverted: lo={lo!r} > hi={hi!r}")
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def clamp_paddle_y(
    y: float, court_y_min: float, court_y_max: float, paddle_height: float
) -> float:
    """Clamp a paddle center ``y`` so the paddle stays fully inside the court.

    The paddle center is confined to
    ``[court_y_min + paddle_height/2, court_y_max - paddle_height/2]`` so a
    paddle edge can never overlap a wall. (Clamping the center rather than the
    edge would let the paddle stick out of the court.)
    """
    half = paddle_height / 2.0
    return clamp(y, court_y_min + half, court_y_max - half)


def paddle_face_plane(
    paddle_x: float, paddle_width: float, ball_radius: float, *, left: bool
) -> float:
    """Return the x-plane at which the ball center first touches a paddle face.

    For the left paddle the contact plane is the paddle's right face offset by
    the ball radius (``paddle_x + width/2 + radius``); for the right paddle it
    is mirrored (``paddle_x - width/2 - radius``). The ball reflects exactly on
    this plane, so it never visually overlaps the paddle body.
    """
    offset = paddle_width / 2.0 + ball_radius
    return paddle_x + offset if left else paddle_x - offset


def integrate_ball(
    x: float, y: float, vx: float, vy: float, dt: float
) -> tuple[float, float]:
    """Advance the ball position by one ``dt`` (semi-implicit Euler).

    No forces act on the ball between collisions, so the velocity-first
    semi-implicit update leaves ``(vx, vy)`` unchanged and the position update
    is exactly linear: ``x += vx*dt``, ``y += vy*dt``. The caller supplies
    ``dt`` (the outer tick, 0.02 s from ``config/pong.yaml``); collisions are
    resolved afterwards by the caller.
    """
    return x + vx * dt, y + vy * dt


def wall_bounce(
    y: float,
    vy: float,
    court_y_min: float,
    court_y_max: float,
    ball_radius: float,
) -> tuple[float, float, str]:
    """Resolve a top/bottom wall bounce for the ball.

    If the ball center is beyond a wall (offset by ``ball_radius``), the
    position is clamped back to the contact point and ``vy`` is inverted when
    the ball is still moving outward. Returns ``(y, vy, event)`` where
    ``event`` is ``"wall_top"``, ``"wall_bottom"`` or ``"none"``. Checking top
    before bottom makes simultaneous violation (impossible at frozen speeds
    and dt) resolve deterministically.
    """
    top = court_y_max - ball_radius
    bottom = court_y_min + ball_radius
    if y > top:
        return top, (-vy if vy > 0.0 else vy), "wall_top"
    if y < bottom:
        return bottom, (-vy if vy < 0.0 else vy), "wall_bottom"
    return y, vy, "none"


def crossing_fraction(prev_x: float, new_x: float, plane: float) -> float | None:
    """Fraction of the step at which ``x`` crossed ``plane``, else ``None``.

    Returns ``t`` in ``[0, 1)`` such that ``prev_x + t * (new_x - prev_x)``
    equals ``plane`` when the segment from ``prev_x`` to ``new_x`` strictly
    crosses the plane, and ``None`` otherwise. The caller is responsible for
    checking that the ball is moving *into* the surface (velocity sign), which
    also prevents the exact post-bounce placement (``new_x == plane``, moving
    away) from re-triggering.
    """
    span = new_x - prev_x
    if span == 0.0:
        return None
    t = (plane - prev_x) / span
    if 0.0 <= t < 1.0:
        return t
    return None


def paddle_impact(ball_y: float, paddle_y: float, paddle_height: float) -> float:
    """Normalized impact location in ``~[-1, 1]`` (PLAN §28).

    ``impact = (ball_y - paddle_y) / (paddle_height / 2)``. Positive = the ball
    hit above the paddle center. The value can slightly exceed 1 when contact
    happens at the outer edge of the reach window (which includes the ball
    radius).
    """
    return (ball_y - paddle_y) / (paddle_height / 2.0)


def in_paddle_reach(
    ball_y: float, paddle_y: float, paddle_height: float, ball_radius: float
) -> bool:
    """Whether the ball center is within the paddle's vertical reach window.

    ``|ball_y - paddle_y| <= paddle_height/2 + ball_radius`` (paddle face plus
    ball radius, PLAN §28).
    """
    return abs(ball_y - paddle_y) <= paddle_height / 2.0 + ball_radius


def deflect_vy(
    vy: float, impact: float, impact_gain: float, max_abs_vy: float
) -> float:
    """Apply the deterministic impact deflection and re-clamp ``|vy|``.

    ``vy_new = vy + impact_gain * impact`` (PLAN §28), then clamped to
    ``[-max_abs_vy, +max_abs_vy]``.

    The clamp exists because repeated impacts could otherwise random-walk
    ``|vy|`` upward without bound across a long rally. ``max_abs_vy`` is not a
    new tunable: the env passes ``paddle_max_speed`` (frozen in
    ``config/pong.yaml``), which guarantees the ball never moves vertically
    faster than a paddle can follow — keeping every serve/rally interceptable
    and avoiding the "paddle cannot reach the ball" failure mode (PLAN §54
    red line: constants are engineering choices, never tuned against score).
    Wall bounces only negate ``vy`` and serves draw within ``serve_vy_range``,
    both of which already satisfy the clamp, so it is applied only here.
    """
    vy = vy + impact_gain * impact
    if vy > max_abs_vy:
        return max_abs_vy
    if vy < -max_abs_vy:
        return -max_abs_vy
    return vy


def fully_past_left(x: float, court_x_min: float, ball_radius: float) -> bool:
    """Whether the whole ball is beyond the left court edge (miss/score)."""
    return x < court_x_min - ball_radius


def fully_past_right(x: float, court_x_max: float, ball_radius: float) -> bool:
    """Whether the whole ball is beyond the right court edge (miss/score)."""
    return x > court_x_max + ball_radius
