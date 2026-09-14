"""Stage 9/10 tests: run recorder, run-directory format, and offline replay
exactness (PLAN §46–47, §56.11–§56.12).

Coverage
--------
- Recorder round-trip: a synthetic scripted PongV1 run (random.Random-seeded
  actions — a scripted controller is allowed in tests only, PLAN §24/§32.6)
  records to a run dir; :meth:`RunRecorder.load` returns every §47 field
  bit-identical to the env's state sequence under the mandated dtypes
  (float64 time, float32 rest, int32 scores), with a consistent summary.
- Run-directory format: all four §46 files exist; config.json round-trips;
  provenance.json carries the required keys; ticks.npz field names are
  exactly the §47 list; finalize is idempotent; run-dir naming is
  collision-safe.
- Sampled activity: a 128-neuron set is capped at 64 with a UserWarning
  (PLAN §44 bounded telemetry); npz row count equals appended rows.
- Replay exactness (§56.12): the headless --frames-out path renders frames
  whose ball/paddle sprite centers match the recorded tick coordinates
  mapped through the shared world-to-pixel transform (tolerance <= 1 px),
  and the transform itself is verified directly.
- Determinism: two headless frame dumps of the same run produce identical
  PNG bytes.

Pygame-dependent tests skip gracefully if pygame is unavailable.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import types
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from flypong.config import load_yaml
from flypong.pong.env import PongV1
from flypong.runtime.recorder import (
    INT_FIELDS,
    MAX_SAMPLED_NEURONS,
    TICK_FIELDS,
    TIME_FIELD,
    RunRecorder,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTER_DT = 0.02
VIEW_SPAN = 0.75  # frozen PLAN §18 view_span (config/vision.yaml)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _norm_error(raw: float) -> float:
    """PLAN §16 normalization (frozen view_span 0.75), kept inline so the
    recorder tests do not depend on the vision package."""
    return float(np.clip(raw / VIEW_SPAN, -1.0, 1.0))


def _record_scripted_run(
    run_dir: Path,
    n_ticks: int = 200,
    *,
    seed: int = 123,
    action_seed: int = 7,
    with_extra: bool = False,
    with_activity: bool = False,
    summary_override: dict | None = None,
):
    """Record a scripted V1-style run; returns (recorder, env, expected).

    ``expected`` maps §47 field -> list of the exact pre-dtype values that
    were appended (the test compares recorded arrays against the mandated
    dtype cast of these values, element-for-element bit-exactly).
    """
    env = PongV1(seed=seed)
    rec = RunRecorder(
        run_dir=run_dir,
        config={"pong": load_yaml("pong")},
        version_label="V1-test",
        name="roundtrip",
    )
    rng = random.Random(action_seed)
    expected: dict[str, list] = {f: [] for f in TICK_FIELDS}

    if with_activity:
        # 128 requested -> capped to 64 (covered explicitly in its own test;
        # here the cap warning is expected and ignored).
        import warnings as _w

        with _w.catch_warnings():
            _w.simplefilter("ignore", UserWarning)
            rec.attach_sampled_activity("visual", list(range(128)))

    for i in range(n_ticks):
        if env.done:
            break
        a = rng.uniform(-1.0, 1.0)
        b = rng.uniform(-1.0, 1.0)
        la = 4.0 + 6.0 * rng.random()
        ra = 4.0 + 6.0 * rng.random()
        lb = 4.0 + 6.0 * rng.random()
        rb = 4.0 + 6.0 * rng.random()

        st = env.step(a, b, dt=OUTER_DT)
        t = env.time  # simulated time of the recorded (post-step) state
        ea = _norm_error(st.ball_y - st.paddle_a_y)
        eb = _norm_error(-(st.ball_y - st.paddle_b_y))

        extra = None
        if with_extra:
            extra = {"rally_hits": st.rally_hits}

        rec.append(
            t,
            st,
            a,
            b,
            (la, ra),
            (lb, rb),
            ea,
            eb,
            extra=extra,
        )
        if with_activity:
            row = np.arange(128, dtype=np.float32) + i  # distinct per tick
            rec.append_activity("visual", row)

        expected[TIME_FIELD].append(float(t))
        expected["ball_x"].append(st.ball_x)
        expected["ball_y"].append(st.ball_y)
        expected["ball_vx"].append(st.ball_vx)
        expected["ball_vy"].append(st.ball_vy)
        expected["paddle_a_y"].append(st.paddle_a_y)
        expected["paddle_b_y"].append(st.paddle_b_y)
        expected["action_a"].append(a)
        expected["action_b"].append(b)
        expected["left_rate_a"].append(la)
        expected["right_rate_a"].append(ra)
        expected["left_rate_b"].append(lb)
        expected["right_rate_b"].append(rb)
        expected["score_a"].append(st.score_a)
        expected["score_b"].append(st.score_b)
        expected["visual_target_a"].append(ea)
        expected["visual_target_b"].append(eb)

    summary = rec.finalize(summary_override)
    return rec, env, expected, summary


def _pygame():
    """Import pygame or skip the calling test (pygame is installed in CI)."""
    return pytest.importorskip("pygame")


# ----------------------------------------------------------------------
# Recorder round-trip (Stage 9 done-when: reproducible from saved state)
# ----------------------------------------------------------------------


class TestRecorderRoundTrip:
    def test_every_field_bit_identical_to_env_sequence(self, tmp_path):
        run_dir = tmp_path / "run"
        _rec, env, expected, _summary = _record_scripted_run(
            run_dir, n_ticks=200, with_extra=True
        )
        loaded = RunRecorder.load(run_dir)

        assert loaded.n_ticks == len(expected[TIME_FIELD])
        assert loaded.n_ticks >= 50, "scripted run too short to be meaningful"

        # Exact §47 dtypes.
        assert loaded.ticks[TIME_FIELD].dtype == np.float64
        for f in TICK_FIELDS:
            if f == TIME_FIELD:
                continue
            want = np.int32 if f in INT_FIELDS else np.float32
            assert loaded.ticks[f].dtype == want, f

        # Bit-identical: the recorded value is exactly the mandated dtype
        # cast of the env's state value, element for element.
        for f in TICK_FIELDS:
            recorded = loaded.ticks[f]
            if f in INT_FIELDS:
                want = np.asarray(expected[f], dtype=np.int32)
            elif f == TIME_FIELD:
                want = np.asarray(expected[f], dtype=np.float64)
            else:
                want = np.asarray([np.float32(v) for v in expected[f]], dtype=np.float32)
            assert recorded.shape == want.shape, f
            assert np.array_equal(recorded, want), f

        # Extra columns round-trip bit-identically under the same rule.
        assert "rally_hits" in loaded.ticks
        want_rally = np.asarray(
            [np.float32(v) for v in (int(x) for x in loaded.ticks["rally_hits"])],
            dtype=np.float32,
        )
        assert np.array_equal(loaded.ticks["rally_hits"], want_rally)

        # Time ticks are strictly increasing and consistent with outer_dt.
        times = loaded.ticks[TIME_FIELD]
        assert np.all(np.diff(times) > 0)
        assert times[-1] == pytest.approx(loaded.n_ticks * OUTER_DT)

    def test_summary_consistent_with_env_counters(self, tmp_path):
        run_dir = tmp_path / "run"
        _rec, env, _expected, summary = _record_scripted_run(run_dir, n_ticks=200)

        assert summary["outer_ticks"] > 0
        assert summary["score_a"] == env.score_a
        assert summary["score_b"] == env.score_b
        assert summary["hit_count"] == env.hit_count
        assert summary["miss_count"] == env.miss_count
        assert summary["serve_count"] == env.serve_count
        assert summary["simulated_duration_s"] == pytest.approx(env.time)
        assert summary["wall_clock_s"] > 0.0
        assert summary["sim_s_per_wall_s"] is not None
        assert summary["version_label"] == "V1-test"

        loaded = RunRecorder.load(run_dir)
        assert loaded.summary["score_a"] == env.score_a
        assert loaded.summary["outer_ticks"] == summary["outer_ticks"]

    def test_caller_summary_overrides_derived_defaults(self, tmp_path):
        run_dir = tmp_path / "run"
        _rec, _env, _expected, summary = _record_scripted_run(
            run_dir, n_ticks=40, summary_override={"hit_count": 999, "note": "manual"}
        )
        assert summary["hit_count"] == 999
        assert summary["note"] == "manual"
        # Non-overridden derived keys survive.
        assert summary["miss_count"] >= 0

    def test_append_after_finalize_raises(self, tmp_path):
        rec = RunRecorder(run_dir=tmp_path / "r")
        state = types.SimpleNamespace(
            ball_x=0.0, ball_y=0.0, ball_vx=0.0, ball_vy=0.0,
            paddle_a_y=0.0, paddle_b_y=0.0, score_a=0, score_b=0,
            last_event="none",
        )
        rec.append(0.02, state, 0.0, 0.0, (1.0, 2.0), (3.0, 4.0), 0.1, -0.1)
        rec.finalize()
        with pytest.raises(RuntimeError):
            rec.append(0.04, state, 0.0, 0.0, (1.0, 2.0), (3.0, 4.0), 0.1, -0.1)

    def test_finalize_is_idempotent(self, tmp_path):
        run_dir = tmp_path / "r"
        rec = RunRecorder(run_dir=run_dir)
        state = types.SimpleNamespace(
            ball_x=0.1, ball_y=0.0, ball_vx=0.5, ball_vy=0.0,
            paddle_a_y=0.0, paddle_b_y=0.0, score_a=1, score_b=2,
            last_event="none",
        )
        rec.append(0.02, state, 0.0, 0.0, (1.0, 2.0), (3.0, 4.0), 0.0, 0.0)
        first = rec.finalize()
        before = {
            p.name: p.read_bytes()
            for p in run_dir.iterdir()
        }
        second = rec.finalize()  # double finalize: no rewrite, no error
        assert second["outer_ticks"] == first["outer_ticks"]
        after = {p.name: p.read_bytes() for p in run_dir.iterdir()}
        assert before == after

    def test_extra_columns_require_consistent_keys(self, tmp_path):
        rec = RunRecorder(run_dir=tmp_path / "r")
        state = types.SimpleNamespace(
            ball_x=0.0, ball_y=0.0, ball_vx=0.0, ball_vy=0.0,
            paddle_a_y=0.0, paddle_b_y=0.0, score_a=0, score_b=0,
            last_event="none",
        )
        rec.append(0.02, state, 0.0, 0.0, (1, 2), (3, 4), 0.0, 0.0, extra={"a": 1.0})
        with pytest.raises(ValueError, match="same key set"):
            rec.append(0.04, state, 0.0, 0.0, (1, 2), (3, 4), 0.0, 0.0, extra={"b": 2.0})
        rec.finalize()

    def test_empty_run_finalize(self, tmp_path):
        rec = RunRecorder(run_dir=tmp_path / "empty")
        summary = rec.finalize()
        assert summary["outer_ticks"] == 0
        assert summary["simulated_duration_s"] == 0.0
        assert summary["serve_count"] == 0
        loaded = RunRecorder.load(tmp_path / "empty")
        assert loaded.n_ticks == 0


# ----------------------------------------------------------------------
# Run-directory format (PLAN §46)
# ----------------------------------------------------------------------


class TestRunDirFormat:
    def test_all_four_files_present(self, tmp_path):
        run_dir = tmp_path / "run"
        _record_scripted_run(run_dir, n_ticks=30)
        for name in ("ticks.npz", "config.json", "summary.json", "provenance.json"):
            assert (run_dir / name).is_file(), name

    def test_ticks_npz_fields_are_exactly_the_plan_47_list(self, tmp_path):
        run_dir = tmp_path / "run"
        _record_scripted_run(run_dir, n_ticks=30, with_extra=False)
        with np.load(run_dir / "ticks.npz", allow_pickle=False) as z:
            assert set(z.files) == set(TICK_FIELDS)
            assert len(z.files) == len(TICK_FIELDS)

    def test_config_json_round_trips_with_run_metadata(self, tmp_path):
        pong_cfg = load_yaml("pong")
        run_dir = tmp_path / "run"
        rec = RunRecorder(
            run_dir=run_dir,
            config={"pong": pong_cfg},
            version_label="V1",
            name="fmt",
            seeds={"game_seed": 42, "brain_a_seed": 1001, "brain_b_seed": 2001},
            graph_threshold=5,
            decoder_info={"population": "DNa02", "bias": 0.0, "scale": 1.0},
        )
        st = types.SimpleNamespace(
            ball_x=0.0, ball_y=0.0, ball_vx=0.5, ball_vy=0.0,
            paddle_a_y=0.0, paddle_b_y=0.0, score_a=0, score_b=0,
            last_event="none",
        )
        rec.append(0.02, st, 0.0, 0.0, (1, 2), (3, 4), 0.0, 0.0)
        rec.finalize()

        payload = json.loads((run_dir / "config.json").read_text())
        # The full frozen config dict round-trips verbatim.
        assert payload["config"] == {"pong": pong_cfg}
        # Plus the §46 run metadata.
        run_meta = payload["run"]
        assert run_meta["seeds"] == {
            "game_seed": 42,
            "brain_a_seed": 1001,
            "brain_b_seed": 2001,
        }
        assert run_meta["graph_threshold"] == 5
        assert run_meta["decoder_info"]["population"] == "DNa02"
        assert run_meta["version_label"] == "V1"
        assert run_meta["mirror_fly_b"] is True  # frozen §35 default
        assert isinstance(run_meta["graph_manifest_hash"], (str, type(None)))

        loaded = RunRecorder.load(run_dir)
        assert loaded.config == payload
        assert loaded.mirror_fly_b is True

    def test_config_json_seeds_default_from_pong_section(self, tmp_path):
        run_dir = tmp_path / "run"
        _record_scripted_run(run_dir, n_ticks=10)
        payload = json.loads((run_dir / "config.json").read_text())
        pong_cfg = load_yaml("pong")
        assert payload["run"]["seeds"]["game_seed"] == pong_cfg["game_seed"]
        assert payload["run"]["seeds"]["brain_a_seed"] == pong_cfg["brain_a_seed"]
        assert payload["run"]["seeds"]["brain_b_seed"] == pong_cfg["brain_b_seed"]

    def test_provenance_json_has_required_keys(self, tmp_path):
        run_dir = tmp_path / "run"
        _record_scripted_run(run_dir, n_ticks=10)
        prov = json.loads((run_dir / "provenance.json").read_text())

        for key in (
            "malecns_version",
            "raw_file_hashes",
            "processed_file_hashes",
            "git_commit",
            "packages",
            "machine",
        ):
            assert key in prov, key
        for pkg in ("python", "numpy", "pygame", "pyarrow"):
            assert pkg in prov["packages"], pkg
            assert prov["packages"][pkg] not in ("", None)
        for mk in ("platform", "machine", "memory_total_bytes"):
            assert mk in prov["machine"], mk
        # Read-only git inspection only: a 40-hex commit or "unknown".
        assert prov["git_commit"] == "unknown" or (
            isinstance(prov["git_commit"], str) and len(prov["git_commit"]) == 40
        )
        # The repository's real manifest was picked up (Stage 2 ran here).
        assert isinstance(prov["raw_file_hashes"], dict)

    def test_run_dir_name_is_timestamped_and_collision_safe(self, tmp_path, monkeypatch):
        import flypong.runtime.recorder as rec_mod

        fixed = datetime(2026, 9, 12, 12, 0, 0)

        class _FixedDatetime(datetime):
            @classmethod
            def now(cls, tz=None):  # noqa: ARG003
                return fixed

        monkeypatch.setattr(rec_mod._dt, "datetime", _FixedDatetime)

        rec1 = RunRecorder(name="my match!", root=tmp_path)
        rec2 = RunRecorder(name="my match!", root=tmp_path)
        assert rec1.run_dir.parent == tmp_path
        # Sanitized: spaces/punctuation become underscores.
        assert rec1.run_dir.name == "20260912_120000_my_match_"
        # Same timestamp -> collision-safe numeric suffix.
        assert rec2.run_dir.name == "20260912_120000_my_match__2"
        assert rec1.run_dir.is_dir() and rec2.run_dir.is_dir()

    def test_load_missing_dir_or_files_raise(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            RunRecorder.load(tmp_path / "nope")
        d = tmp_path / "partial"
        d.mkdir()
        (d / "ticks.npz").write_bytes(b"")
        with pytest.raises(FileNotFoundError):
            RunRecorder.load(d)


# ----------------------------------------------------------------------
# Sampled activity: bounded telemetry (PLAN §44)
# ----------------------------------------------------------------------


class TestSampledActivity:
    def test_128_neuron_set_caps_at_64_with_warning(self, tmp_path):
        run_dir = tmp_path / "r"
        rec = RunRecorder(run_dir=run_dir)
        with pytest.warns(UserWarning, match="capping"):
            kept = rec.attach_sampled_activity("visual", list(range(128)))
        assert kept == MAX_SAMPLED_NEURONS == 64

        state = types.SimpleNamespace(
            ball_x=0.0, ball_y=0.0, ball_vx=0.0, ball_vy=0.0,
            paddle_a_y=0.0, paddle_b_y=0.0, score_a=0, score_b=0,
            last_event="none",
        )
        rows = 5
        for i in range(rows):
            rec.append(0.02 * (i + 1), state, 0.0, 0.0, (1, 2), (3, 4), 0.0, 0.0)
            rec.append_activity("visual", np.full(128, i, dtype=np.float32))
        rec.finalize()

        loaded = RunRecorder.load(run_dir)
        # npz row count == appended rows, bounded neuron axis.
        mat = loaded.sampled_activity["visual"]
        assert mat.shape == (rows, 64)
        assert mat.dtype == np.float32
        # The kept neurons are the FIRST 64 requested indices, values sliced.
        assert np.array_equal(loaded.sampled_indices["visual"], np.arange(64))
        for i in range(rows):
            assert np.array_equal(mat[i], np.full(64, i, dtype=np.float32))

    def test_full_and_capped_row_lengths_both_accepted(self, tmp_path):
        rec = RunRecorder(run_dir=tmp_path / "r")
        with pytest.warns(UserWarning):
            rec.attach_sampled_activity("optic", list(range(100)))
        rec.append_activity("optic", np.arange(100, dtype=np.float32))  # full row
        rec.append_activity("optic", np.zeros(64, dtype=np.float32))    # capped row
        with pytest.raises(ValueError, match="activity row"):
            rec.append_activity("optic", np.zeros(10, dtype=np.float32))

    def test_duplicate_attach_and_unknown_set_raise(self, tmp_path):
        rec = RunRecorder(run_dir=tmp_path / "r")
        rec.attach_sampled_activity("visual", [1, 2, 3])
        with pytest.raises(ValueError, match="already attached"):
            rec.attach_sampled_activity("visual", [4, 5, 6])
        with pytest.raises(KeyError, match="never attached"):
            rec.append_activity("descending", [0.0])
        rec.finalize()

    def test_sets_under_limit_are_kept_verbatim(self, tmp_path):
        rec = RunRecorder(run_dir=tmp_path / "r")
        kept = rec.attach_sampled_activity("descending", [7, 3, 99])
        assert kept == 3
        rec.append_activity("descending", [1.5, 2.5, 3.5])
        rec.finalize()
        loaded = RunRecorder.load(tmp_path / "r")
        assert np.array_equal(loaded.sampled_indices["descending"], np.array([7, 3, 99]))
        assert np.array_equal(
            loaded.sampled_activity["descending"],
            np.array([[1.5, 2.5, 3.5]], dtype=np.float32),
        )


# ----------------------------------------------------------------------
# Replay exactness (PLAN §56.12) — headless frame dump vs recorded ticks
# ----------------------------------------------------------------------


class TestReplayExactness:
    @pytest.fixture()
    def tiny_run(self, tmp_path):
        run_dir = tmp_path / "tiny"
        _record_scripted_run(run_dir, n_ticks=30)
        return run_dir

    def _window(self, run_dir):
        from flypong.runtime.replay import ReplayWindow

        return ReplayWindow(run_dir, fps=50.0)

    def _sprite_center(self, frame, exclude_rects, color):
        """Center of mass of exact-``color`` pixels outside ``exclude_rects``."""
        pygame = _pygame()
        arr = pygame.surfarray.array3d(frame)  # (w, h, 3)
        mask = (
            (arr[:, :, 0] == color[0])
            & (arr[:, :, 1] == color[1])
            & (arr[:, :, 2] == color[2])
        )
        for r in exclude_rects:
            mask[max(0, r.left) : r.right, max(0, r.top) : r.bottom] = False
        ys, xs = np.nonzero(mask.T)  # rows=y, cols=x
        assert xs.size > 20, "sprite not found in frame"
        return float(xs.mean()), float(ys.mean()), int(xs.size)

    def test_world_to_pixel_transform_corners_center_and_axis(self):
        pygame = _pygame()
        from flypong.pong.renderer import world_to_pixel

        court = (-1.0, 1.0, -0.75, 0.75)
        rect = pygame.Rect(10, 20, 301, 151)
        # World corners land exactly on the inclusive pixel corners.
        assert world_to_pixel(-1.0, -0.75, court, rect) == (10.0, 170.0)
        assert world_to_pixel(1.0, 0.75, court, rect) == (310.0, 20.0)
        # Center of the world = center of the rect (pixel-exact here).
        assert world_to_pixel(0.0, 0.0, court, rect) == (160.0, 95.0)
        # World +y is up (screen rows grow down).
        assert world_to_pixel(0.0, 0.75, court, rect)[1] == 20
        assert world_to_pixel(0.0, -0.75, court, rect)[1] == 170

    def test_dumped_ball_center_of_mass_matches_tick_position(self, tmp_path, tiny_run):
        pygame = _pygame()
        from flypong.pong.renderer import BALL_COLOR, world_to_pixel

        window = self._window(tiny_run)
        layout = window.layout
        out = tmp_path / "frames"
        ticks = list(window.tick_range(5, 36, 10))
        assert ticks, "expected sampled ticks"
        paths = window.dump_frames(out, start=5, stop=36, step=10)
        assert [p.name for p in paths] == [f"frame_{t:06d}.png" for t in ticks]

        loaded = RunRecorder.load(tiny_run)
        exclude = [layout["title"], layout["eye_a"], layout["eye_b"], layout["raster"], layout["caption"]]
        for path, tick in zip(paths, ticks):
            frame = pygame.image.load(str(path))
            cx, cy, npix = self._sprite_center(frame, exclude, BALL_COLOR)
            wx, wy = world_to_pixel(
                float(loaded.ticks["ball_x"][tick]),
                float(loaded.ticks["ball_y"][tick]),
                window.court,
                layout["court"],
            )
            assert abs(cx - wx) <= 1.0, f"tick {tick}: ball x {cx} vs {wx}"
            assert abs(cy - wy) <= 1.0, f"tick {tick}: ball y {cy} vs {wy}"
            # Ball sprite size sanity: ~pi*r^2 for r ~ 12 px.
            assert 100 < npix < 3000

    def test_dumped_paddle_centers_match_tick_positions(self, tmp_path, tiny_run):
        pygame = _pygame()
        from flypong.pong.renderer import (
            PADDLE_A_COLOR,
            PADDLE_B_COLOR,
            world_to_pixel,
        )

        window = self._window(tiny_run)
        layout = window.layout
        out = tmp_path / "frames"
        ticks = list(window.tick_range(0, 30, 11))
        paths = window.dump_frames(out, start=0, stop=30, step=11)
        assert len(paths) == len(ticks) >= 2

        loaded = RunRecorder.load(tiny_run)
        exclude = [layout["title"], layout["eye_a"], layout["eye_b"], layout["raster"], layout["caption"]]
        for path, tick in zip(paths, ticks):
            frame = pygame.image.load(str(path))
            for side, color, px_world, field in (
                ("A", PADDLE_A_COLOR, window._paddle_ax, "paddle_a_y"),
                ("B", PADDLE_B_COLOR, window._paddle_bx, "paddle_b_y"),
            ):
                cx, cy, npix = self._sprite_center(frame, exclude, color)
                wx, wy = world_to_pixel(
                    px_world,
                    float(loaded.ticks[field][tick]),
                    window.court,
                    layout["court"],
                )
                assert abs(cx - wx) <= 1.0, f"tick {tick} paddle {side} x: {cx} vs {wx}"
                assert abs(cy - wy) <= 1.0, f"tick {tick} paddle {side} y: {cy} vs {wy}"
                assert npix > 50

    def test_render_frame_layout_keys_and_tick_values(self, tiny_run):
        pygame = _pygame()
        from flypong.pong.renderer import compute_layout

        window = self._window(tiny_run)
        loaded = RunRecorder.load(tiny_run)
        tick = min(7, loaded.n_ticks - 1)
        frame = window.render_frame(tick)
        assert frame.get_size() == window.size
        # §42/§63 layout keys are all present and consistent with the size.
        assert set(window.layout) == {
            "title", "court", "raster", "eye_a", "eye_b",
            "rates_a", "rates_b", "cmd_a", "cmd_b", "caption",
        }
        assert window.layout["court"] == compute_layout(*window.size)["court"]
        # Rendering a different tick must reflect the recorded coordinates:
        # pick two ticks with distinct ball positions and compare the frames.
        xs = loaded.ticks["ball_x"]
        first, second = 0, int(np.argmax(np.abs(xs - xs[0])))
        if second != first:
            f1 = window.render_frame(first)
            f2 = window.render_frame(second)
            assert pygame.surfarray.array3d(f1).tobytes() != pygame.surfarray.array3d(f2).tobytes()


# ----------------------------------------------------------------------
# Determinism: two headless dumps -> identical PNG bytes (PLAN §48/§56.12)
# ----------------------------------------------------------------------


class TestReplayDeterminism:
    def test_two_headless_dumps_produce_identical_png_bytes(self, tmp_path):
        _pygame()
        run_dir = tmp_path / "run"
        _record_scripted_run(run_dir, n_ticks=40)

        from flypong.runtime.replay import ReplayWindow

        paths1 = ReplayWindow(run_dir).dump_frames(tmp_path / "dump1", start=0, stop=40, step=7)
        paths2 = ReplayWindow(run_dir).dump_frames(tmp_path / "dump2", start=0, stop=40, step=7)
        assert [p.name for p in paths1] == [p.name for p in paths2]
        assert len(paths1) == len(range(0, 40, 7))
        for p1, p2 in zip(paths1, paths2):
            assert p1.read_bytes() == p2.read_bytes(), p1.name

    def test_render_run_cli_headless_dump(self, tmp_path):
        """End-to-end CLI check of the documented headless workflow."""
        run_dir = tmp_path / "run"
        _record_scripted_run(run_dir, n_ticks=40)

        base = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "render_run.py"),
            str(run_dir),
        ]

        def _dump(out: Path) -> subprocess.CompletedProcess:
            cmd = base + [
                "--frames-out", str(out),
                "--start", "0", "--stop", "12", "--step", "5",
            ]
            return subprocess.run(cmd, capture_output=True, text=True,
                                  cwd=str(REPO_ROOT), timeout=120)

        out = tmp_path / "cli_frames"
        proc = _dump(out)
        assert proc.returncode == 0, proc.stderr
        names = sorted(p.name for p in out.glob("frame_*.png"))
        assert names == ["frame_000000.png", "frame_000005.png", "frame_000010.png"]
        # The CLI prints the §49-style run summary before rendering.
        assert "outer ticks" in proc.stdout
        assert "Fly A" in proc.stdout

        # A second identical CLI dump must be byte-identical (determinism).
        out2 = tmp_path / "cli_frames2"
        proc2 = _dump(out2)
        assert proc2.returncode == 0, proc2.stderr
        for n in names:
            assert (out / n).read_bytes() == (out2 / n).read_bytes()

    def test_cli_rejects_missing_run_dir(self, tmp_path):
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "render_run.py"),
            str(tmp_path / "nope"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=60)
        assert proc.returncode == 2
        assert "not found" in proc.stderr
