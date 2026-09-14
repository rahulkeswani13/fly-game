"""Minimal custom Pong environment (Stage 8; PLAN §26–29, §37, §40, §47).

ANTI-CHEATING API BOUNDARY (PLAN §24): this module knows NOTHING about
neurons, spikes, connectomes, photoreceptors, or decoders. ``PongEnv`` accepts
only signed paddle actions in ``[-1, 1]`` per player and exposes only
geometric game state. There is no pygame import anywhere in this module (and
none in :mod:`flypong.pong.physics`); rendering and neural code live elsewhere.

Determinism (PLAN §28, §39, §48): physics are fully deterministic — no random
bounce noise, no per-hit speed-up. The only stochastic element is the serve
``vy`` draw, taken from a seeded ``random.Random`` (``game_seed`` from
``config/pong.yaml`` unless overridden). Given the same seed and the same
action sequence, two envs produce bit-identical trajectories.

Coordinates (PLAN §26, frozen in ``config/pong.yaml``): court ``x`` in
``[-1, 1]``, ``y`` in ``[-0.75, 0.75]``; paddle A is the LEFT paddle (fly A),
paddle B the RIGHT paddle (fly B). Positive serve direction = ball initially
moves toward ``+x`` (the right side).

Timing (PLAN §14): ``dt`` is supplied strictly by the caller on every
``step()`` — normally the outer tick ``outer_dt_s = 0.02`` s. The env never
invents its own timestep and does not tie anything to wall-clock time.

Scoring / serve policy (PLAN §40, frozen): first to ``target_score`` (5)
wins; ``serve_policy == "alternate"`` (the only supported policy — anything
else raises at construction) flips the serve direction after EVERY point,
regardless of who scored. The initial serve direction is chosen by the caller
via ``reset(serve_direction)``; the ``vy`` component is drawn uniformly from
``serve_vy_range`` with re-draws until ``|vy| >= serve_min_abs_vy`` so serves
are never perfectly horizontal (PLAN §27).

Point/reset semantics (PLAN §37): when the ball leaves the court, the env
updates the score/counters, flips the serve direction per policy, and
re-serves immediately within the same ``step()`` call — the returned
:class:`PongState` is the freshly served state while ``last_event`` still
records the scoring event (``miss_left`` / ``miss_right``). The brief
simulated pause around a point is expressed by the caller via
:meth:`PongEnv.pause_tick` (a deliberate no-op): the env holds the freshly
served ball frozen and does not advance time; neural state decay during the
pause is the runtime's business, never the env's.

Vertical speed clamp (documented per PLAN §28 "clamp speeds if required"):
after a paddle impact, ``|ball_vy|`` is clamped to ``paddle_max_speed``
(0.9 u/s). Rationale: the ball must never move vertically faster than a
paddle can follow, otherwise rallies become geometrically uninterceptable
(PLAN §55 failure mode H). This is a derived bound from existing frozen
config values, not a new tunable, and is not optimized against outcomes
(PLAN §54).

Event values (``PongState.last_event``): ``"none"``, ``"wall_top"``,
``"wall_bottom"``, ``"paddle_hit_a"``, ``"paddle_hit_b"``, ``"miss_left"``,
``"miss_right"`` — plus one V0-only extension ``"wall_right"`` for the
reflecting right wall (paddle B's replacement; a plain normal reflection with
no deflection and no score, PLAN §29).
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from flypong.config import load_yaml
from flypong.pong.physics import (
    clamp,
    clamp_paddle_y,
    crossing_fraction,
    deflect_vy,
    fully_past_left,
    fully_past_right,
    in_paddle_reach,
    integrate_ball,
    paddle_face_plane,
    paddle_impact,
    wall_bounce,
)

__all__ = [
    "EVENT_NONE",
    "EVENT_WALL_TOP",
    "EVENT_WALL_BOTTOM",
    "EVENT_PADDLE_HIT_A",
    "EVENT_PADDLE_HIT_B",
    "EVENT_MISS_LEFT",
    "EVENT_MISS_RIGHT",
    "EVENT_WALL_RIGHT",
    "LAST_EVENTS",
    "PongState",
    "PongEnv",
    "PongV0",
    "PongV1",
]

# last_event values (see module docstring for the V0-only "wall_right").
EVENT_NONE = "none"
EVENT_WALL_TOP = "wall_top"
EVENT_WALL_BOTTOM = "wall_bottom"
EVENT_PADDLE_HIT_A = "paddle_hit_a"
EVENT_PADDLE_HIT_B = "paddle_hit_b"
EVENT_MISS_LEFT = "miss_left"
EVENT_MISS_RIGHT = "miss_right"
EVENT_WALL_RIGHT = "wall_right"  # V0-only: reflecting right wall (PLAN §29)

LAST_EVENTS = (
    EVENT_NONE,
    EVENT_WALL_TOP,
    EVENT_WALL_BOTTOM,
    EVENT_PADDLE_HIT_A,
    EVENT_PADDLE_HIT_B,
    EVENT_MISS_LEFT,
    EVENT_MISS_RIGHT,
    EVENT_WALL_RIGHT,
)

#: What replaces the right side: paddle B (base/V1) or a reflecting wall (V0).
_RIGHT_SIDE_PADDLE = "paddle"
_RIGHT_SIDE_WALL = "wall"


@dataclass(frozen=True)
class PongState:
    """Compact, immutable snapshot of the game state (PLAN §47 field names).

    ``paddle_a_y`` / ``paddle_b_y`` are paddle centers; ``score_a`` is the
    left player's score, ``score_b`` the right player's. ``rally_hits`` counts
    fly-paddle contacts since the current serve (wall bounces do not count).
    In V0 ``paddle_b_y`` is always ``0.0`` — the right side is a wall, not a
    paddle (PLAN §29).
    """

    ball_x: float
    ball_y: float
    ball_vx: float
    ball_vy: float
    paddle_a_y: float
    paddle_b_y: float
    score_a: int
    score_b: int
    last_event: str
    rally_hits: int


class PongEnv:
    """Base Pong environment: left paddle (A) vs right paddle (B).

    Parameters
    ----------
    config:
        A mapping with the ``config/pong.yaml`` keys. ``None`` (default)
        loads the frozen repository config. All physics constants are
        injected from here; none are hardcoded.
    seed:
        Seed for the serve ``vy`` draw. ``None`` (default) uses the config's
        ``game_seed``. Same seed + same action sequence = bit-identical
        trajectories (PLAN §39, §48).
    """

    #: What occupies the right side (overridden by :class:`PongV0`).
    right_side: str = _RIGHT_SIDE_PADDLE

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        seed: int | None = None,
    ) -> None:
        cfg: Mapping[str, Any] = dict(config) if config is not None else load_yaml("pong")

        (self.court_x_min, self.court_x_max) = (float(v) for v in cfg["court_x"])
        (self.court_y_min, self.court_y_max) = (float(v) for v in cfg["court_y"])
        if self.court_x_min >= self.court_x_max or self.court_y_min >= self.court_y_max:
            raise ValueError("court_x/court_y must be (min, max) with min < max")

        self.left_paddle_x = float(cfg["left_paddle_x"])
        self.right_paddle_x = float(cfg["right_paddle_x"])
        self.paddle_height = float(cfg["paddle_height"])
        self.paddle_width = float(cfg["paddle_width"])
        self.ball_radius = float(cfg["ball_radius"])
        self.ball_speed_x = float(cfg["ball_speed_x_units_per_s"])
        self.paddle_max_speed = float(cfg["paddle_max_speed_units_per_s"])
        self.impact_gain = float(cfg["impact_gain"])
        self.outer_dt_s = float(cfg["outer_dt_s"])
        self.target_score = int(cfg["target_score"])

        self.serve_policy = str(cfg["serve_policy"])
        if self.serve_policy != "alternate":
            raise ValueError(
                f"unsupported serve_policy {self.serve_policy!r}: "
                "only the frozen 'alternate' policy is implemented (PLAN §40)"
            )

        self.serve_vy_min, self.serve_vy_max = (float(v) for v in cfg["serve_vy_range"])
        self.serve_min_abs_vy = float(cfg["serve_min_abs_vy"])
        if self.serve_vy_min >= self.serve_vy_max:
            raise ValueError("serve_vy_range must be (min, max) with min < max")
        if max(abs(self.serve_vy_min), abs(self.serve_vy_max)) <= self.serve_min_abs_vy:
            raise ValueError(
                "serve_vy_range must admit |vy| > serve_min_abs_vy, otherwise "
                "the non-horizontal serve re-draw never terminates"
            )
        if self.paddle_height >= self.court_y_max - self.court_y_min:
            raise ValueError("paddle_height must be smaller than the court height")
        if self.ball_speed_x <= 0.0 or self.paddle_max_speed <= 0.0:
            raise ValueError("ball_speed_x and paddle_max_speed must be positive")
        if self.impact_gain < 0.0:
            raise ValueError("impact_gain must be non-negative")
        if self.target_score < 1:
            raise ValueError("target_score must be >= 1")

        # Deterministic vertical-speed ceiling (see module docstring): the
        # ball never outruns a paddle vertically. Derived from frozen config.
        self._max_abs_vy = self.paddle_max_speed

        # Contact planes for the ball CENTER at first paddle-face contact.
        self._plane_a = paddle_face_plane(
            self.left_paddle_x, self.paddle_width, self.ball_radius, left=True
        )
        self._plane_b = paddle_face_plane(
            self.right_paddle_x, self.paddle_width, self.ball_radius, left=False
        )
        # Reflecting right wall (V0): the ball center's contact plane.
        self._plane_wall_right = self.court_x_max - self.ball_radius

        self.seed = int(seed) if seed is not None else int(cfg["game_seed"])
        self._rng = random.Random(self.seed)

        # Mutable game state; established by reset() (also called here so a
        # constructed env is immediately stepable and deterministic).
        self.time = 0.0
        self.hit_count = 0  # fly-paddle contacts (walls never count, §31)
        self.miss_count = 0
        self.serve_count = 0
        self._score_a = 0
        self._score_b = 0
        self._rally_hits = 0
        self._last_event = EVENT_NONE
        self._serve_direction = 1.0
        self._paddle_a_y = 0.0
        self._paddle_b_y = 0.0
        self._ball = (0.0, 0.0, 0.0, 0.0)
        self.reset()

    # ------------------------------------------------------------------
    # Read-only views (for observations, telemetry, tests — PLAN §30, §47)
    # ------------------------------------------------------------------

    @property
    def state(self) -> PongState:
        """Latest :class:`PongState` snapshot."""
        return self._build_state()

    @property
    def serve_direction(self) -> float:
        """Direction of the live ball: ``+1.0`` toward ``+x``, ``-1.0`` toward ``-x``."""
        return self._serve_direction

    @property
    def ball_x(self) -> float:
        return self._ball[0]

    @property
    def ball_y(self) -> float:
        return self._ball[1]

    @property
    def ball_vx(self) -> float:
        return self._ball[2]

    @property
    def ball_vy(self) -> float:
        return self._ball[3]

    @property
    def paddle_a_y(self) -> float:
        return self._paddle_a_y

    @property
    def paddle_b_y(self) -> float:
        return self._paddle_b_y

    # §30-style aliases.
    left_paddle_y = paddle_a_y
    right_paddle_y = paddle_b_y

    @property
    def score_a(self) -> int:
        return self._score_a

    @property
    def score_b(self) -> int:
        return self._score_b

    @property
    def done(self) -> bool:
        """True once either player reaches ``target_score`` (PLAN §40).

        V0 never scores, so V0 is never ``done`` (endless practice mode).
        """
        return self._score_a >= self.target_score or self._score_b >= self.target_score

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset(self, serve_direction: float = 1.0) -> PongState:
        """Full match reset with a deterministic serve.

        Re-seeds the RNG from the construction seed, zeroes scores, counters
        and time, and serves with the given direction (``+1.0`` = toward the
        right side, ``-1.0`` = toward the left; any nonzero magnitude is
        normalized to its sign). Given the same seed, the same
        ``serve_direction`` always yields the same serve.
        """
        self._rng = random.Random(self.seed)
        self.time = 0.0
        self.hit_count = 0
        self.miss_count = 0
        self.serve_count = 0
        self._score_a = 0
        self._score_b = 0
        self._last_event = EVENT_NONE
        self._paddle_a_y = 0.0
        self._paddle_b_y = 0.0
        self._serve(1.0 if serve_direction >= 0.0 else -1.0)
        return self._build_state()

    def pause_tick(self) -> None:
        """No-op hook for the post-point pause (PLAN §37).

        The environment advances nothing and holds the freshly served ball
        frozen; callers invoke this for as many ticks as the pause should
        last while neural state decays on its own. Brains are NOT the env's
        business — this exists purely so the outer loop can express the §37
        pause explicitly.
        """
        return None

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def step(
        self,
        left_action: float,
        right_action: float = 0.0,
        *,
        dt: float,
    ) -> PongState:
        """Advance the game by one caller-supplied ``dt`` (outer tick).

        Parameters
        ----------
        left_action:
            Paddle A (left) velocity command in ``[-1, 1]``; clamped. Paddle
            velocity is ``paddle_max_speed * action``.
        right_action:
            Paddle B (right) velocity command in ``[-1, 1]``; clamped.
            Ignored by :class:`PongV0` (the right side is a wall).
        dt:
            Seconds to advance (the outer tick, 0.02 s from config; strictly
            from the caller, keyword-only so it cannot be silently omitted).

        Returns
        -------
        PongState
            The state AFTER this tick. When a point is scored this is the
            freshly re-served state and ``last_event`` records the scoring
            event. Within one tick, collision events are resolved in a fixed
            order — paddle/right-wall crossing, then top/bottom walls, then
            scoring — which keeps sub-tick ordering deterministic at the
            outer-tick scale (PLAN §14).

        Raises
        ------
        RuntimeError
            If called after :attr:`done` is True (the match is over;
            ``reset()`` starts a new one).
        ValueError
            If ``dt`` is not positive.
        """
        if self.done:
            raise RuntimeError(
                "match is over (target_score reached); call reset() to start a new one"
            )
        if not dt > 0.0:
            raise ValueError(f"dt must be positive, got {dt!r}")
        dt = float(dt)

        # 1. Paddles react to this tick's actions (velocity clamped by the
        #    paddle's court confinement).
        self._paddle_a_y = clamp_paddle_y(
            self._paddle_a_y + self.paddle_max_speed * clamp(left_action, -1.0, 1.0) * dt,
            self.court_y_min,
            self.court_y_max,
            self.paddle_height,
        )
        if self.right_side == _RIGHT_SIDE_PADDLE:
            self._paddle_b_y = clamp_paddle_y(
                self._paddle_b_y
                + self.paddle_max_speed * clamp(right_action, -1.0, 1.0) * dt,
                self.court_y_min,
                self.court_y_max,
                self.paddle_height,
            )

        # 2. Integrate the ball (semi-implicit Euler; no forces in between).
        prev_x, prev_y, vx, vy = self._ball
        x, y = integrate_ball(prev_x, prev_y, vx, vy, dt)

        event = EVENT_NONE

        # 3a. Left paddle (A): ball moving left crossing A's face plane.
        if vx < 0.0:
            t = crossing_fraction(prev_x, x, self._plane_a)
            if t is not None:
                y_cross = prev_y + t * (y - prev_y)
                if in_paddle_reach(y_cross, self._paddle_a_y, self.paddle_height, self.ball_radius):
                    x = self._plane_a
                    vy = deflect_vy(
                        vy,
                        paddle_impact(y_cross, self._paddle_a_y, self.paddle_height),
                        self.impact_gain,
                        self._max_abs_vy,
                    )
                    vx = -vx  # magnitude preserved: no per-hit speed-up (§27)
                    event = EVENT_PADDLE_HIT_A
                    self._rally_hits += 1
                    self.hit_count += 1

        # 3b. Right side: paddle B (V1/base) or reflecting wall (V0).
        elif vx > 0.0:
            if self.right_side == _RIGHT_SIDE_PADDLE:
                t = crossing_fraction(prev_x, x, self._plane_b)
                if t is not None:
                    y_cross = prev_y + t * (y - prev_y)
                    if in_paddle_reach(
                        y_cross, self._paddle_b_y, self.paddle_height, self.ball_radius
                    ):
                        x = self._plane_b
                        vy = deflect_vy(
                            vy,
                            paddle_impact(y_cross, self._paddle_b_y, self.paddle_height),
                            self.impact_gain,
                            self._max_abs_vy,
                        )
                        vx = -vx
                        event = EVENT_PADDLE_HIT_B
                        self._rally_hits += 1
                        self.hit_count += 1
            else:  # V0 reflecting right wall: normal reflection, no deflection,
                # no score ever awarded at the right edge (PLAN §29).
                t = crossing_fraction(prev_x, x, self._plane_wall_right)
                if t is not None:
                    x = self._plane_wall_right
                    vx = -vx
                    event = EVENT_WALL_RIGHT

        # 3c. Top/bottom walls: invert vy, clamp position back inside.
        y, vy, wall_event = wall_bounce(
            y, vy, self.court_y_min, self.court_y_max, self.ball_radius
        )
        if wall_event != EVENT_NONE and event == EVENT_NONE:
            event = wall_event

        # 4. Score detection: ball fully past a court edge.
        scored: str | None = None
        if fully_past_left(x, self.court_x_min, self.ball_radius):
            scored = EVENT_MISS_LEFT
        elif fully_past_right(x, self.court_x_max, self.ball_radius):
            scored = EVENT_MISS_RIGHT

        if scored is not None:
            event = scored  # the tick's last_event records the scoring event
            self._register_point(scored)
        else:
            self._ball = (x, y, vx, vy)

        self._last_event = event
        self.time += dt
        return self._build_state()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _register_point(self, event: str) -> None:
        """Register the ball leaving the court, flip the serve, and re-serve.

        ``event`` is ``miss_left`` or ``miss_right``. In V1 a miss scores for
        the opponent (``miss_left`` -> point B, ``miss_right`` -> point A);
        V0 never scores (its only miss is on the left, and it just records a
        miss and re-serves, PLAN §29). The serve policy "alternate" is frozen
        (PLAN §40): the direction flips after EVERY point/miss, regardless of
        who scored — never tuned.
        """
        self.miss_count += 1
        if self.right_side == _RIGHT_SIDE_PADDLE:
            if event == EVENT_MISS_LEFT:
                self._score_b += 1
            else:
                self._score_a += 1
        self._serve(-self._serve_direction)

    def _serve(self, direction: float) -> None:
        """Serve deterministically: ball at court center, seeded ``vy`` draw.

        ``vx = direction * ball_speed_x``; ``vy`` is drawn uniformly from
        ``serve_vy_range`` with re-draws until ``|vy| >= serve_min_abs_vy``
        (never perfectly horizontal, PLAN §27). Termination is guaranteed by
        the constructor's range validation.
        """
        vy = 0.0
        while abs(vy) < self.serve_min_abs_vy:
            vy = self._rng.uniform(self.serve_vy_min, self.serve_vy_max)
        self._serve_direction = direction
        self._ball = (0.0, 0.0, direction * self.ball_speed_x, vy)
        self._rally_hits = 0
        self.serve_count += 1

    def _build_state(self) -> PongState:
        x, y, vx, vy = self._ball
        return PongState(
            ball_x=x,
            ball_y=y,
            ball_vx=vx,
            ball_vy=vy,
            paddle_a_y=self._paddle_a_y,
            paddle_b_y=self._paddle_b_y,
            score_a=self._score_a,
            score_b=self._score_b,
            last_event=self._last_event,
            rally_hits=self._rally_hits,
        )

    # ------------------------------------------------------------------
    # Internal testing seams (PLAN §56.10 deterministic scenario setup).
    # Not part of the public anti-cheating API; they inject plain physics
    # state only and perform no validation.
    # ------------------------------------------------------------------

    def _set_ball(self, x: float, y: float, vx: float, vy: float) -> None:
        """Place the ball directly (deterministic test scenarios only)."""
        self._ball = (float(x), float(y), float(vx), float(vy))

    def _set_paddles(self, a_y: float | None = None, b_y: float | None = None) -> None:
        """Place paddle centers directly (clamped to the court)."""
        if a_y is not None:
            self._paddle_a_y = clamp_paddle_y(
                a_y, self.court_y_min, self.court_y_max, self.paddle_height
            )
        if b_y is not None and self.right_side == _RIGHT_SIDE_PADDLE:
            self._paddle_b_y = clamp_paddle_y(
                b_y, self.court_y_min, self.court_y_max, self.paddle_height
            )


class PongV0(PongEnv):
    """V0: left fly paddle vs. a reflecting right wall (PLAN §29).

    The right wall returns the ball like a paddle hit with no deflection
    beyond the wall normal (``vx`` inverted, ``vy`` untouched) and no score is
    ever awarded at the right edge. A miss happens only when the ball crosses
    the LEFT edge: record the miss, re-serve, continue (no AI opponent). The
    frozen "alternate" serve policy still flips the serve direction after
    every miss so practice serves vary deterministically.

    Metrics (PLAN §31): ``hit_count`` (fly paddle contacts), ``miss_count``
    (left-edge misses), ``serve_count``. ``paddle_b_y`` in every state is
    ``0.0`` (there is no right paddle) and ``right_action`` is ignored.
    Because V0 never scores, :attr:`done` is always False.
    """

    right_side = _RIGHT_SIDE_WALL

    def step(
        self,
        left_action: float,
        right_action: float = 0.0,
        *,
        dt: float,
    ) -> PongState:
        """Advance V0 by one tick; ``right_action`` is ignored (wall side)."""
        return super().step(left_action, 0.0, dt=dt)


class PongV1(PongEnv):
    """V1: two fly paddles, classic scoring (PLAN §34–36, §40).

    A miss at either edge scores for the opponent (``miss_left`` -> point B,
    ``miss_right`` -> point A); the match ends at ``target_score``
    (:attr:`done`). After every point the serve direction alternates (frozen
    policy, PLAN §40) and the env re-serves immediately; brains are never
    reset or even known to the env (PLAN §37).
    """
