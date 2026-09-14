"""Stage 8 tests: Pong environment and physics (PLAN §26–29, §40, §56.10).

Deterministic and seeded throughout. Covers wall bounces, paddle impacts and
deflection sign, clamping, serve properties, scoring with the frozen
"alternate" serve policy, V0's reflecting right wall and miss counter,
bit-exact determinism, rally interceptability via a test-only scripted perfect
tracker, and the pygame-free / neural-free API boundary (PLAN §24, §45).
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import math
import os
import random
import subprocess
import sys
import types
from pathlib import Path

import pytest

from flypong.pong import physics
from flypong.pong.env import (
    EVENT_MISS_LEFT,
    EVENT_MISS_RIGHT,
    EVENT_NONE,
    EVENT_PADDLE_HIT_A,
    EVENT_WALL_RIGHT,
    EVENT_WALL_TOP,
    LAST_EVENTS,
    PongEnv,
    PongState,
    PongV0,
    PongV1,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTER_DT = 0.02


# ----------------------------------------------------------------------
# Helpers (TEST ONLY — a scripted "perfect tracker" is allowed here, never
# in flypong/; PLAN §56.10 rally sanity, §32.6 no hidden controller).
# ----------------------------------------------------------------------


def _fold(pos: float, lo: float, hi: float) -> float:
    """Triangle-wave fold of ``pos`` into ``[lo, hi]`` (perfect prediction)."""
    span = hi - lo
    m = math.fmod(pos - lo, 2.0 * span)
    if m < 0.0:
        m += 2.0 * span
    return lo + (m if m <= span else 2.0 * span - m)


def _tracker_action(env: PongEnv, side: str) -> float:
    """Predictive interception tracker: aim the paddle at the ball's
    wall-reflected y at the moment it reaches the paddle's face plane."""
    s = env.state
    if side == "a":
        if s.ball_vx >= 0.0:
            return 0.0  # ball moving away: hold position
        plane = env.left_paddle_x + env.paddle_width / 2 + env.ball_radius
        dist = s.ball_x - plane
        own = s.paddle_a_y
    else:
        if s.ball_vx <= 0.0:
            return 0.0
        plane = env.right_paddle_x - env.paddle_width / 2 - env.ball_radius
        dist = plane - s.ball_x
        own = s.paddle_b_y
    speed = abs(s.ball_vx)
    if dist <= 0.0 or speed == 0.0:
        return 0.0
    t = dist / speed
    lo = env.court_y_min + env.ball_radius
    hi = env.court_y_max - env.ball_radius
    target = _fold(s.ball_y + s.ball_vy * t, lo, hi)
    return max(-1.0, min(1.0, (target - own) * 20.0))


def _force_miss(env: PongEnv, side: str, max_steps: int = 20) -> PongState:
    """Place the ball just inside one edge moving outward and step until the
    miss is registered (deterministic test scenario helper)."""
    if side == "left":
        env._set_ball(env.court_x_min, 0.0, -env.ball_speed_x, 0.0)
        event = EVENT_MISS_LEFT
    else:
        env._set_ball(env.court_x_max, 0.0, env.ball_speed_x, 0.0)
        event = EVENT_MISS_RIGHT
    for _ in range(max_steps):
        state = env.step(0.0, 0.0, dt=OUTER_DT)
        if state.last_event == event:
            return state
    raise AssertionError(f"expected {event} within {max_steps} steps")


# ----------------------------------------------------------------------
# Physics unit tests (pure functions)
# ----------------------------------------------------------------------


class TestPhysicsUnits:
    def test_clamp_paddle_y_confines_paddle_inside_court(self):
        # court_y [-0.75, 0.75], paddle_height 0.28 -> center in [-0.61, 0.61]
        assert physics.clamp_paddle_y(0.8, -0.75, 0.75, 0.28) == pytest.approx(0.61)
        assert physics.clamp_paddle_y(-0.8, -0.75, 0.75, 0.28) == pytest.approx(-0.61)
        assert physics.clamp_paddle_y(0.0, -0.75, 0.75, 0.28) == 0.0

    def test_wall_bounce_inverts_vy_and_clamps_inside(self):
        y, vy, event = physics.wall_bounce(0.73, 0.5, -0.75, 0.75, 0.025)
        assert y == pytest.approx(0.725)  # court_y_max - ball_radius
        assert vy == pytest.approx(-0.5)
        assert event == "wall_top"
        y, vy, event = physics.wall_bounce(-0.73, -0.5, -0.75, 0.75, 0.025)
        assert y == pytest.approx(-0.725)
        assert vy == pytest.approx(0.5)
        assert event == "wall_bottom"
        y, vy, event = physics.wall_bounce(0.1, -0.5, -0.75, 0.75, 0.025)
        assert (y, vy, event) == (0.1, -0.5, "none")

    def test_deflect_vy_adds_impact_term_and_clamps(self):
        # impact above center adds upward vy (PLAN §28: vy += gain * impact)
        assert physics.deflect_vy(0.0, 0.5, 0.5, 0.9) == pytest.approx(0.25)
        assert physics.deflect_vy(0.0, -0.5, 0.5, 0.9) == pytest.approx(-0.25)
        # clamp: the env passes paddle_max_speed so |vy| can never outrun a
        # paddle vertically (documented in flypong/pong/physics.py).
        assert physics.deflect_vy(0.8, 1.2, 0.5, 0.9) == pytest.approx(0.9)
        assert physics.deflect_vy(-0.8, -1.2, 0.5, 0.9) == pytest.approx(-0.9)

    def test_fully_past_edges(self):
        assert physics.fully_past_left(-1.026, -1.0, 0.025)
        assert not physics.fully_past_left(-1.024, -1.0, 0.025)
        assert physics.fully_past_right(1.026, 1.0, 0.025)
        assert not physics.fully_past_right(1.024, 1.0, 0.025)

    def test_crossing_fraction_and_reach(self):
        # crossing halfway through the step
        assert physics.crossing_fraction(0.0, -0.02, -0.01) == pytest.approx(0.5)
        assert physics.crossing_fraction(0.0, 0.02, -0.01) is None
        assert physics.crossing_fraction(0.0, 0.0, 0.0) is None  # no motion
        # reach window: paddle face + ball radius
        assert physics.in_paddle_reach(0.165, 0.0, 0.28, 0.025)
        assert not physics.in_paddle_reach(0.166, 0.0, 0.28, 0.025)


# ----------------------------------------------------------------------
# Environment-level behavior (PLAN §56.10)
# ----------------------------------------------------------------------


class TestWallBounce:
    def test_env_wall_bounce_inverts_vy_and_keeps_ball_inside(self):
        env = PongV1(seed=42)
        env.reset(serve_direction=1)
        env._set_paddles(a_y=0.0, b_y=0.0)
        env._set_ball(0.0, 0.72, 0.1, 0.5)
        state = env.step(0.0, 0.0, dt=OUTER_DT)
        assert state.last_event == EVENT_WALL_TOP
        assert state.ball_y == pytest.approx(env.court_y_max - env.ball_radius)
        assert state.ball_vy == pytest.approx(-0.5)
        assert abs(state.ball_y) <= env.court_y_max


class TestPaddleHit:
    def _run_until(self, env: PongEnv, event: str, max_steps: int = 200) -> PongState:
        for _ in range(max_steps):
            state = env.step(0.0, 0.0, dt=OUTER_DT)
            if state.last_event == event:
                return state
        raise AssertionError(f"event {event!r} did not occur within {max_steps} steps")

    def test_paddle_hit_inverts_vx_and_deflects_by_impact_location(self):
        env = PongV1(seed=42)
        env.reset(serve_direction=1)
        env._set_paddles(a_y=0.0, b_y=0.0)
        plane_a = env.left_paddle_x + env.paddle_width / 2 + env.ball_radius

        # Ball aimed above paddle center: impact > 0 -> vy kicked upward.
        env._set_ball(0.0, 0.10, -env.ball_speed_x, 0.0)
        state = self._run_until(env, EVENT_PADDLE_HIT_A)
        assert state.ball_vx == pytest.approx(env.ball_speed_x)  # inverted, same |v|
        assert state.ball_vy > 0.0
        assert state.ball_vy == pytest.approx(0.5 * (0.10 / 0.14))  # gain * impact
        assert state.ball_x == pytest.approx(plane_a)  # reflected at first contact
        assert state.rally_hits == 1
        assert env.hit_count == 1

        # Mirror: below center -> downward deflection.
        env2 = PongV1(seed=42)
        env2.reset(serve_direction=1)
        env2._set_paddles(a_y=0.0, b_y=0.0)
        env2._set_ball(0.0, -0.10, -env.ball_speed_x, 0.0)
        state = self._run_until(env2, EVENT_PADDLE_HIT_A)
        assert state.ball_vy < 0.0
        assert state.ball_vy == pytest.approx(0.5 * (-0.10 / 0.14))

    def test_extreme_actions_are_clamped(self):
        env_a = PongV1(seed=42)
        env_b = PongV1(seed=42)
        env_a.reset(serve_direction=1)
        env_b.reset(serve_direction=1)
        s_a = env_a.step(5.0, -7.0, dt=OUTER_DT)
        s_b = env_b.step(1.0, -1.0, dt=OUTER_DT)
        # |action| > 1 behaves exactly like |action| == 1.
        assert s_a == s_b
        assert s_a.paddle_a_y == pytest.approx(env_a.paddle_max_speed * OUTER_DT)
        assert s_a.paddle_b_y == pytest.approx(-env_a.paddle_max_speed * OUTER_DT)

    def test_paddle_y_clamped_at_court_bounds(self):
        env = PongV1(seed=42)
        env.reset(serve_direction=-1)
        for _ in range(200):
            env.step(1.0, -1.0, dt=OUTER_DT)
        bound = env.court_y_max - env.paddle_height / 2
        assert env.paddle_a_y == bound  # exact clamp value, never beyond
        assert env.paddle_b_y == -bound
        for _ in range(50):  # holding the action keeps it pinned
            env.step(1.0, -1.0, dt=OUTER_DT)
        assert env.paddle_a_y == bound


class TestServe:
    def test_serve_properties(self):
        env = PongV1(seed=42)
        state = env.reset(serve_direction=1)
        assert (state.ball_x, state.ball_y) == (0.0, 0.0)
        assert state.ball_vx == pytest.approx(env.ball_speed_x)
        assert abs(state.ball_vy) >= 0.05  # never perfectly horizontal (§27)
        assert env.serve_vy_min <= state.ball_vy <= env.serve_vy_max
        assert env.serve_count == 1

        state = env.reset(serve_direction=-1)
        assert state.ball_vx == pytest.approx(-env.ball_speed_x)
        assert abs(state.ball_vy) >= 0.05

    def test_serve_deterministic_same_seed_different_otherwise(self):
        vy_a = PongV1(seed=42).reset(serve_direction=1).ball_vy
        vy_b = PongV1(seed=42).reset(serve_direction=1).ball_vy
        assert vy_a == vy_b  # bit-exact
        vy_c = PongV1(seed=43).reset(serve_direction=1).ball_vy
        assert vy_c != vy_a

    def test_reset_direction_sign_normalized(self):
        env = PongV1(seed=42)
        assert env.reset(serve_direction=0.0).ball_vx > 0.0  # >= 0 -> toward +x
        assert env.reset(serve_direction=-2.0).ball_vx < 0.0


class TestScoring:
    def test_miss_scores_opponent_and_serve_alternates(self):
        env = PongV1(seed=42)
        env.reset(serve_direction=1)

        state = _force_miss(env, "right")
        assert state.last_event == EVENT_MISS_RIGHT
        assert state.score_a == 1 and state.score_b == 0
        assert env.serve_direction == -1.0  # alternate policy flipped (§40)
        assert state.ball_x == 0.0  # re-served within the same step
        assert env.serve_count == 2
        assert state.rally_hits == 0

        state = _force_miss(env, "right")
        assert state.score_a == 2
        assert env.serve_direction == 1.0  # flipped back

        state = _force_miss(env, "left")
        assert state.last_event == EVENT_MISS_LEFT
        assert state.score_b == 1 and state.score_a == 2
        assert env.serve_direction == -1.0

    def test_target_score_ends_match_and_locks_step(self):
        env = PongV1(seed=42)
        env.reset(serve_direction=1)
        while env.score_a < env.target_score:
            _force_miss(env, "right")
        assert env.score_a == env.target_score
        assert env.done
        assert not PongV1(seed=42).done  # fresh env not done
        with pytest.raises(RuntimeError):
            env.step(0.0, 0.0, dt=OUTER_DT)

    def test_nonpositive_dt_rejected(self):
        env = PongV1(seed=42)
        env.reset(1)
        with pytest.raises(ValueError):
            env.step(0.0, 0.0, dt=0.0)
        with pytest.raises(ValueError):
            env.step(0.0, 0.0, dt=-0.02)


class TestV0:
    def test_right_wall_reflects_and_never_scores(self):
        env = PongV0(seed=42)
        env.reset(serve_direction=1)
        wall_events = 0
        for _ in range(600):
            state = env.step(0.0, dt=OUTER_DT)  # §30 call style: left action only
            assert state.last_event != EVENT_MISS_RIGHT  # no score at right edge
            assert state.score_a == 0 and state.score_b == 0
            assert state.ball_x <= env.court_x_max
            assert not env.done
            if state.last_event == EVENT_WALL_RIGHT:
                wall_events += 1
                assert state.ball_vx < 0.0  # returned toward the fly
        assert wall_events >= 1  # the wall actually reflected the ball

    def test_miss_left_increments_counter_and_reserves(self):
        env = PongV0(seed=42)
        env.reset(serve_direction=1)
        env._set_paddles(a_y=0.6)  # park the fly paddle far from the ball path
        env._set_ball(-0.5, -0.5, -env.ball_speed_x, 0.0)
        state = None
        for _ in range(60):
            state = env.step(0.0, dt=OUTER_DT)
            if state.last_event == EVENT_MISS_LEFT:
                break
        assert state is not None and state.last_event == EVENT_MISS_LEFT
        assert env.miss_count == 1
        assert env.serve_count == 2  # initial serve + re-serve after miss
        assert env.hit_count == 0
        assert (state.score_a, state.score_b) == (0, 0)  # V0 never scores
        assert state.ball_x == 0.0  # re-served, rally continues
        assert env.serve_direction == -1.0  # alternate policy applies in V0 too
        assert not env.done

    def test_right_action_ignored(self):
        env_a = PongV0(seed=42)
        env_b = PongV0(seed=42)
        env_a.reset(1)
        env_b.reset(1)
        assert env_a.step(0.0, 1.0, dt=OUTER_DT) == env_b.step(0.0, 0.0, dt=OUTER_DT)
        assert env_a.state.paddle_b_y == 0.0  # there is no right paddle


class TestDeterminism:
    def _scripted_actions(self, n: int, seed: int) -> list[tuple[float, float]]:
        rng = random.Random(seed)
        return [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]

    def test_same_seed_same_actions_bit_identical(self):
        actions = self._scripted_actions(3000, 20260912)
        env1 = PongV1(seed=42)
        env2 = PongV1(seed=42)
        env1.reset(serve_direction=1)
        env2.reset(serve_direction=1)
        steps = 0
        for a_left, a_right in actions:
            assert env1.done == env2.done
            if env1.done:
                break
            s1 = env1.step(a_left, a_right, dt=OUTER_DT)
            s2 = env2.step(a_left, a_right, dt=OUTER_DT)
            assert s1 == s2  # frozen dataclass eq == bit-exact floats
            assert env1.hit_count == env2.hit_count
            assert env1.miss_count == env2.miss_count
            assert env1.serve_count == env2.serve_count
            assert env1.time == env2.time
            steps += 1
        assert steps >= 1000  # the run was long enough to be meaningful

    def test_different_seed_diverges(self):
        env1 = PongV1(seed=42)
        env2 = PongV1(seed=43)
        env1.reset(serve_direction=1)
        env2.reset(serve_direction=1)
        diverged = False
        for _ in range(50):
            s1 = env1.step(0.1, -0.1, dt=OUTER_DT)
            s2 = env2.step(0.1, -0.1, dt=OUTER_DT)
            if s1 != s2:
                diverged = True
                break
        assert diverged  # different serve vy -> different trajectories

    def test_pong_state_is_immutable(self):
        env = PongV1(seed=42)
        state = env.step(0.0, 0.0, dt=OUTER_DT)
        with pytest.raises(dataclasses.FrozenInstanceError):
            state.ball_x = 1.0


class TestRallySanity:
    def test_perfect_tracker_holds_v0_rally_against_wall(self):
        env = PongV0(seed=42)
        env.reset(serve_direction=1)
        max_rally = 0
        for _ in range(4000):
            action = _tracker_action(env, "a")
            state = env.step(action, dt=OUTER_DT)
            max_rally = max(max_rally, state.rally_hits)
            assert state.last_event != EVENT_MISS_LEFT  # never misses
        assert env.miss_count == 0
        assert max_rally >= 10  # sustained rally: speeds are interceptable
        assert env.hit_count >= 10
        assert (env.score_a, env.score_b) == (0, 0)

    def test_perfect_tracker_holds_v1_rally(self):
        env = PongV1(seed=42)
        env.reset(serve_direction=1)
        max_rally = 0
        for _ in range(4000):
            left = _tracker_action(env, "a")
            right = _tracker_action(env, "b")
            state = env.step(left, right, dt=OUTER_DT)
            max_rally = max(max_rally, state.rally_hits)
            assert state.last_event == EVENT_NONE or state.last_event in (
                EVENT_PADDLE_HIT_A,
                "paddle_hit_b",
                EVENT_WALL_TOP,
                "wall_bottom",
            )
        assert env.miss_count == 0
        assert max_rally >= 14  # both sides intercept: rally never ends
        assert not env.done


class TestApiBoundaries:
    @staticmethod
    def _imports_pygame(module: types.ModuleType) -> bool:
        """AST scan of a module's source for any pygame import statement."""
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(alias.name.startswith("pygame") for alias in node.names):
                    return True
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("pygame"):
                    return True
        return False

    def test_no_pygame_in_env_or_physics_modules(self):
        import flypong.pong.env as env_mod
        import flypong.pong.physics as phys_mod
        import flypong.pong as pkg_mod

        # 1. AST scan: no pygame import statement anywhere in the source.
        for mod in (env_mod, phys_mod, pkg_mod):
            assert not self._imports_pygame(mod), (
                f"{mod.__name__} must not import pygame (PLAN §26, §45)"
            )
            # 2. Attribute scan: no imported module is pygame or a submodule.
            for value in vars(mod).values():
                if isinstance(value, types.ModuleType):
                    assert not value.__name__.startswith("pygame")

        # 3. Fresh-interpreter scan: importing the env/physics must not pull
        #    pygame in transitively.
        script = (
            "import sys; import flypong.pong.env, flypong.pong.physics; "
            "sys.exit(1 if 'pygame' in sys.modules else 0)"
        )
        env_vars = dict(os.environ)
        env_vars["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env_vars.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
            env=env_vars,
            timeout=60,
        )
        assert proc.returncode == 0, f"pygame leaked into pong imports:\n{proc.stderr}"

    def test_no_neural_modules_imported_by_pong(self):
        """API boundary (PLAN §24): the env knows nothing about neurons."""
        script = (
            "import sys; import flypong.pong; "
            "bad = [m for m in sys.modules if m.startswith(('flypong.brain', "
            "'flypong.vision', 'flypong.connectome'))]; "
            "sys.exit(1 if bad else 0)"
        )
        env_vars = dict(os.environ)
        env_vars["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env_vars.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
            env=env_vars,
            timeout=60,
        )
        assert proc.returncode == 0, f"neural modules leaked into flypong.pong:\n{proc.stderr}"

    def test_step_signature_takes_only_actions_and_dt(self):
        params = list(inspect.signature(PongEnv.step).parameters)
        assert params == ["self", "left_action", "right_action", "dt"]
        assert set(LAST_EVENTS) == {
            EVENT_NONE,
            "wall_top",
            "wall_bottom",
            "paddle_hit_a",
            "paddle_hit_b",
            EVENT_MISS_LEFT,
            EVENT_MISS_RIGHT,
            EVENT_WALL_RIGHT,
        }
