"""Stage 4 tests: egocentric vision, retinal mapping, mirroring (PLAN §56.5–56.6).

Unit tests use a tiny synthetic visual input map built through the real
``build_visual_input_map`` pipeline (no ``data/`` dependence). One slow
integration test rebuilds the real map from the raw MaleCNS annotations +
connectivity stream and verifies the WING reference counts (3,335 R1-R6 +
811 R8) and the left/right encoding separation; it also pins the frozen
artifact's sha256 against ``data/processed/graph_manifest.json``.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from flypong import config
from flypong.vision.observation import (
    mirror_error,
    normalize_error,
    render_egocentric_view,
)
from flypong.vision.retina import Retina, build_visual_input_map

REPO_ROOT = Path(__file__).resolve().parent.parent
METADATA_PARQUET = REPO_ROOT / "data" / "processed" / "neuron_metadata.parquet"
RAW_EDGES = (
    REPO_ROOT / "data" / "raw" / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"
)
REAL_MAP = REPO_ROOT / "data" / "processed" / "visual_input_map.parquet"
MANIFEST = REPO_ROOT / "data" / "processed" / "graph_manifest.json"

# WING-verified counts for MaleCNS v1.0 (docs/data_sources.md): WING wires
# 3,335 of 3,377 R1-R6 (42 lack L1/L2/L3 column anchors) and all 811 R8p+R8y.
WING_R16_MAPPED = 3_335
WING_R8_MAPPED = 811


# ---------------------------------------------------------------------------
# tiny synthetic map (exercises the real builder; no data/ dependence)
# ---------------------------------------------------------------------------

# Hexes (1,1) (4,1) (6,1) (7,1) per eye -> with the WING viewport the left-eye
# receptors land at vf_x -1.0, -0.4, 0.0, +0.2 and the mirrored right eye at
# +1.0, +0.4, 0.0, -0.2. (6,1) sits exactly on the panoramic midline.
TINY_HEXES = [(1.0, 1.0), (4.0, 1.0), (6.0, 1.0), (7.0, 1.0)]
TINY_VFX_L = [-1.0, -0.4, 0.0, 0.2]
TINY_VFX_R = [1.0, 0.4, 0.0, -0.2]


def tiny_metadata() -> pl.DataFrame:
    """12 retained neurons: anchors, 9 photoreceptors (8 R1-R6, 1 R8p), a DN."""
    rows = {
        "node_index": list(range(12)),
        "body_id": [
            100,
            101,
            102,
            103,
            104,
            105,
            106,
            107,
            2**53 + 1,  # float64-unsafe ID: must survive untouched (PLAN §56.2)
            109,
            110,
            111,
        ],
        "type": [
            "L1",      # anchor, not driven
            "R1-R6",   # left eye 1..4
            "R1-R6",
            "R1-R6",
            "R1-R6",
            "R1-R6",   # right eye 5..8
            "R1-R6",
            "R1-R6",
            "R1-R6",
            "R8p",     # node 9: mapped, but not in V0/V1 driven kinds
            "R1-R6",   # node 10: no votes -> unwired
            "DNa02",   # descending neuron, not a photoreceptor
        ],
        "root_side": [
            None,
            "L", "L", "L", "L",
            "R", "R", "R", "R",
            "L",
            "L",
            "R",
        ],
    }
    return pl.DataFrame(rows)


def tiny_votes() -> dict[int, tuple[float, float]]:
    votes = {}
    for i, hexes in enumerate(TINY_HEXES):
        votes[1 + i] = hexes        # left R1-R6 (nodes 1-4)
        votes[5 + i] = hexes        # right R1-R6 (nodes 5-8)
    votes[9] = (4.0, 1.0)           # R8p shares left-eye column (4,1)
    return votes


@pytest.fixture
def tiny_map_path(tmp_path: Path) -> Path:
    out = tmp_path / "visual_input_map.parquet"
    build_visual_input_map(
        tiny_metadata(), out, column_votes=tiny_votes(), vote_confidence={}
    )
    return out


# ---------------------------------------------------------------------------
# observation: conventions, mirroring (PLAN §16, §35, §56.6)
# ---------------------------------------------------------------------------


class TestObservation:
    def test_image_shape_dtype_background_peak(self):
        img = render_egocentric_view(0.0)
        assert img.shape == (64, 128)
        assert img.dtype == np.uint8
        assert img.max() == 255  # bright target
        assert img[0, 0] == 0 and img[-1, -1] == 0  # black background
        row = int(np.unravel_index(img.argmax(), img.shape)[0])
        assert 30 <= row <= 33  # vertical center row (fixed in V0/V1)

    def test_sign_convention_e_positive_is_right(self):
        right = render_egocentric_view(+0.5)
        left = render_egocentric_view(-0.5)
        col_right = int(np.unravel_index(right.argmax(), right.shape)[1])
        col_left = int(np.unravel_index(left.argmax(), left.shape)[1])
        assert col_right > 64 > col_left  # e > 0 = right side of the field
        center = render_egocentric_view(0.0)
        col_center = int(np.unravel_index(center.argmax(), center.shape)[1])
        assert 60 <= col_center <= 67  # straight ahead

    def test_mirror_error_negates(self):
        assert mirror_error(0.4) == -0.4
        assert mirror_error(-0.4) == 0.4
        assert mirror_error(0.0) == 0.0

    def test_mirrored_view_is_horizontal_flip(self):
        e = 0.3
        mirrored = render_egocentric_view(-e, mirrored=True)
        plain = render_egocentric_view(e)
        np.testing.assert_array_equal(mirrored, plain)  # bitwise (§35 identity)
        flipped = np.fliplr(render_egocentric_view(-e))
        np.testing.assert_array_equal(mirrored, flipped)

    def test_error_clipping(self):
        np.testing.assert_array_equal(
            render_egocentric_view(5.0), render_egocentric_view(1.0)
        )
        np.testing.assert_array_equal(
            render_egocentric_view(-5.0, mirrored=True), render_egocentric_view(1.0)
        )

    def test_normalize_error_uses_view_span(self):
        # §16: e = clip(error / view_span, -1, 1), frozen view_span 0.75.
        assert normalize_error(0.75) == 1.0
        assert normalize_error(-0.75) == -1.0
        assert normalize_error(0.3) == pytest.approx(0.4)
        assert normalize_error(0.3, view_span=0.5) == pytest.approx(0.6)
        assert normalize_error(-2.0) == -1.0

    def test_deterministic(self):
        np.testing.assert_array_equal(
            render_egocentric_view(0.42), render_egocentric_view(0.42)
        )


# ---------------------------------------------------------------------------
# frozen map builder + integrity (synthetic)
# ---------------------------------------------------------------------------


class TestVisualInputMap:
    def test_schema_and_dtypes(self, tiny_map_path):
        frame = pl.read_parquet(tiny_map_path)
        assert frame.height == 10  # 10 photoreceptors (8 wired R1-R6, R8p, 1 unwired)
        assert frame.schema["node_index"] == pl.UInt32
        assert frame.schema["body_id"] == pl.UInt64
        assert frame.schema["vf_x"] == pl.Float32
        assert frame.schema["wired"] == pl.Boolean
        # Body IDs above 2**53 must survive untouched (PLAN §56.2).
        ids = frame["body_id"].to_numpy()
        assert ids.dtype == np.uint64
        assert int(ids.max()) == 2**53 + 1

    def test_sorted_unique_node_indices_in_range(self, tiny_map_path):
        frame = pl.read_parquet(tiny_map_path)
        nodes = frame["node_index"].to_numpy()
        assert np.all(np.diff(nodes) > 0)  # sorted, unique
        assert nodes.min() >= 0 and nodes.max() < 12
        # Only photoreceptor kinds are present.
        assert set(frame["kind"].to_list()) <= {"R1-R6", "R8p", "R8y"}

    def test_wired_rows_have_valid_visual_field_coordinates(self, tiny_map_path):
        frame = pl.read_parquet(tiny_map_path)
        wired = frame.filter(pl.col("wired"))
        vf = wired["vf_x"].to_numpy()
        assert np.all(np.isfinite(vf))
        assert np.all(vf >= -1.0) and np.all(vf <= 1.0)

    def test_wing_adapted_viewport_geometry(self, tiny_map_path):
        # Rows sorted by node_index: 0-3 = left R1-R6 (nodes 1-4),
        # 4-7 = right R1-R6 (nodes 5-8), 8 = R8p (node 9), 9 = unwired.
        frame = pl.read_parquet(tiny_map_path).sort("node_index")
        vfx = frame["vf_x"].to_list()
        for offset, expected in ((0, TINY_VFX_L), (4, TINY_VFX_R)):
            for i, want in enumerate(expected):
                assert vfx[offset + i] == pytest.approx(want, abs=1e-5)
        # Same axial column on both eyes -> same midline coordinate.
        assert vfx[2] == pytest.approx(vfx[6], abs=1e-5)
        # R8p reuses the R1-R6 per-eye bounds (WING visual.py).
        assert vfx[8] == pytest.approx(-0.4, abs=1e-5)
        # vf_y: single hex row -> zero vertical span -> center (0.0).
        wired_y = frame.filter(pl.col("wired"))["vf_y"].to_list()
        assert all(vy == pytest.approx(0.0, abs=1e-6) for vy in wired_y)

    def test_unmapped_photoreceptor_recorded_not_dropped(self, tiny_map_path):
        frame = pl.read_parquet(tiny_map_path).sort("node_index")
        row = frame.filter(pl.col("node_index") == 10)
        assert row.height == 1
        assert not row["wired"][0]          # recorded with wired=false...
        assert row["vf_x"][0] != row["vf_x"][0]  # ...NaN coordinate (no votes)
        assert row["eye"][0] == "L"         # eye known; only the column is missing

    def test_deterministic_build(self, tmp_path):
        outs = []
        for i in range(2):
            out = tmp_path / f"map{i}.parquet"
            build_visual_input_map(
                tiny_metadata(), out, column_votes=tiny_votes(), vote_confidence={}
            )
            outs.append(hashlib.sha256(out.read_bytes()).hexdigest())
        assert outs[0] == outs[1]


# ---------------------------------------------------------------------------
# retina encoder: moving target (§56.5), mirror (§56.6), low-pass, reset
# ---------------------------------------------------------------------------


class TestRetina:
    def test_driven_population_excludes_r8_and_unwired(self, tiny_map_path):
        retina = Retina(tiny_map_path)
        assert retina.driven_kinds == ("R1-R6",)  # V0/V1 drive R1-R6 only
        assert retina.n_driven == 8  # nodes 1-4 + 5-8; R8p node 9 excluded
        assert set(retina.node_indices.tolist()) == {1, 2, 3, 4, 5, 6, 7, 8}

    def test_driven_kinds_can_include_r8(self, tiny_map_path):
        retina = Retina(tiny_map_path, driven_kinds=("R1-R6", "R8p"))
        assert retina.n_driven == 9  # node 9 (R8p) joins

    def test_encode_returns_current_drive_arrays(self, tiny_map_path):
        retina = Retina(tiny_map_path)
        nodes, values = retina.encode(0.0)
        assert nodes.dtype == np.uint32
        assert values.dtype == np.float32
        assert nodes.shape == values.shape == (retina.n_driven,)
        assert float(config.load_config("brain")["input_gain"]) == 1.0
        assert np.all(values >= 0.0)  # intensity drive is non-negative

    def test_moving_target_changes_pattern(self, tiny_map_path):
        # §56.5: different target positions modulate different photoreceptors.
        # Frozen Stage 5 polarity (dark_on_background): the target REMOVES
        # drive at its retinotopic location, so the driven set is the deepest
        # modulation (depth = background - value) — the mirror image of the
        # bright encoder's "brightest" set.
        left_nodes, left_values = Retina(tiny_map_path).encode(-0.5)
        right_nodes, right_values = Retina(tiny_map_path).encode(+0.5)
        np.testing.assert_array_equal(left_nodes, right_nodes)
        assert not np.array_equal(left_values, right_values)

        def deepest(values):
            depth = values.max() - values
            return set(np.flatnonzero(depth > 0.5 * depth.max()).tolist())

        dom_l = deepest(left_values)
        dom_r = deepest(right_values)
        assert dom_l and dom_r
        assert dom_l.isdisjoint(dom_r)  # modulated sets are disjoint
        # Left target modulates left-field receptors (vf_x < 0) and vice versa.
        vf = Retina(tiny_map_path).vf_x
        assert float(vf[list(dom_l)].mean()) < 0.0
        assert float(vf[list(dom_r)].mean()) > 0.0
        # Cross-drive at the opposite side's deepest spot is negligible: the
        # value there stays at the uniform background level.
        peak_r = int(np.argmin(right_values))
        peak_l = int(np.argmin(left_values))
        assert left_values[peak_r] > 0.95 * left_values.max()
        assert right_values[peak_l] > 0.95 * right_values.max()

    def test_midline_target_drives_midline_receptors(self, tiny_map_path):
        retina = Retina(tiny_map_path)
        _, values = retina.encode(0.0)
        peak = int(np.argmin(values))  # frozen polarity: target = deepest spot
        assert abs(float(retina.vf_x[peak])) < 1e-5  # the (6,1) midline column

    def test_mirror_sign_reversal(self, tiny_map_path):
        # §56.6: Fly B's mirrored observation of the negated error reproduces
        # Fly A's pattern exactly.
        retina_a = Retina(tiny_map_path)
        retina_b = Retina(tiny_map_path)
        nodes_a, values_a = retina_a.encode(0.4)
        nodes_b, values_b = retina_b.encode(-0.4, mirrored=True)
        np.testing.assert_array_equal(nodes_a, nodes_b)
        np.testing.assert_array_equal(values_a, values_b)  # bitwise identity

    def test_encode_image_low_level_api(self, tiny_map_path):
        image = render_egocentric_view(0.0)
        nodes, values = Retina(tiny_map_path).encode(image)
        nodes2, values2 = Retina(tiny_map_path).encode(0.0)  # fresh: same image
        np.testing.assert_array_equal(nodes, nodes2)
        np.testing.assert_array_equal(values, values2)
        black = np.zeros_like(image)
        _, black_values = Retina(tiny_map_path).encode_image(black)
        # Frozen dark_on_background polarity (Stage 5, §52-D): a target-absent
        # (black) image is uniform tonic illumination at background_drive, not
        # zero drive — the encoder removes drive only where the target is.
        background = float(config.load_yaml("vision")["background_drive"])
        np.testing.assert_allclose(black_values, background, rtol=0, atol=1e-6)
        retina = Retina(tiny_map_path)
        with pytest.raises(ValueError):
            retina.encode_image(np.zeros((10, 10), dtype=np.uint8))

    def test_lowpass_converges_to_steady_state(self, tiny_map_path):
        retina = Retina(tiny_map_path)
        retina.reset()
        traces = [retina.encode(0.25)[1] for _ in range(40)]
        column = int(np.argmin(traces[-1]))  # deepest spot under the held target
        values = np.array([t[column] for t in traces])
        # Frozen dark polarity: the drive falls monotonically as the spot's
        # filtered depth builds, then converges to the steady state.
        assert np.all(np.diff(values) <= 1e-6)
        assert values[-1] < values[0]
        depth_last = max(float(values[-2] - values[-1]), 1e-6)
        assert abs(values[-1] - values[-2]) <= 1e-3 * depth_last  # converged

    def test_lowpass_time_constant_respects_dt(self, tiny_map_path):
        # A longer tick must move the state further toward steady state
        # (frozen dark polarity: further DOWN toward the spot's steady drive).
        r1 = Retina(tiny_map_path)
        r2 = Retina(tiny_map_path)
        _, short = r1.encode(0.5, dt_ms=20.0)
        _, long_dt = r2.encode(0.5, dt_ms=100.0)
        assert np.all(long_dt <= short)

    def test_reset_zeroes_filter_state(self, tiny_map_path):
        retina = Retina(tiny_map_path)
        _, first = retina.encode(0.3)
        for _ in range(25):
            retina.encode(0.3)
        retina.reset()  # new match (PLAN §37)
        _, after_reset = retina.encode(0.3)
        np.testing.assert_array_equal(first, after_reset)  # bitwise fresh start

    def test_filter_state_is_per_instance(self, tiny_map_path):
        # Per-fly dynamic state (PLAN §7.3): instances never interfere, so an
        # interleaved second fly reproduces the solo schedule exactly.
        r1 = Retina(tiny_map_path)
        r2 = Retina(tiny_map_path)
        _, a1 = r1.encode(0.5)
        for _ in range(5):
            _, _ = r2.encode(-0.5)  # different fly, different stimulus
        _, a2 = r1.encode(0.5)
        # Solo twin of r1's exact two-tick schedule:
        solo = Retina(tiny_map_path)
        _, s1 = solo.encode(0.5)
        _, s2 = solo.encode(0.5)
        np.testing.assert_array_equal(a1, s1)  # r2's activity did not touch r1
        np.testing.assert_array_equal(a2, s2)
        assert not np.array_equal(a1, a2)  # r1's own state did advance


# ---------------------------------------------------------------------------
# frozen configuration
# ---------------------------------------------------------------------------


class TestFrozenConfig:
    def test_plan_18_values_unchanged(self):
        vision = config.load_yaml("vision")
        assert vision["image_width"] == 128
        assert vision["image_height"] == 64
        assert vision["target_sigma_px"] == 3.0
        assert vision["input_lowpass_ms"] == 30
        assert vision["view_span"] == 0.75

    def test_stage4_mapping_constants(self):
        vision = config.load_yaml("vision")
        assert vision["eye_axis"] == "axial_cartesian"
        assert vision["eye_side_source"] == "root_side"
        assert vision["left_viewport_span"] == 0.60
        assert vision["right_viewport_offset"] == 0.40
        assert vision["right_eye_mirrored"] is True
        assert vision["r8_included"] is True
        assert vision["driven_kinds"] == ["R1-R6"]

    def test_brain_drive_form_and_gain(self):
        brain = config.load_yaml("brain")
        assert brain["input_drive_form"] == "injected_current"
        assert brain["input_gain"] == 1.0


def test_vision_package_never_imports_pong():
    # PLAN §24 boundary: nothing under flypong/vision may touch Pong state.
    vision_dir = REPO_ROOT / "flypong" / "vision"
    for path in vision_dir.glob("*.py"):
        source = path.read_text()
        assert "flypong.pong" not in source, f"{path.name} references flypong.pong"
        assert "flypong.runtime" not in source, f"{path.name} references runtime"


# ---------------------------------------------------------------------------
# calibration battery schedules (PLAN §19: fixed target positions)
# ---------------------------------------------------------------------------


class TestCalibrationBattery:
    def test_battery_labels_and_structure(self):
        from flypong.vision.calibration import TICK_MS, calibration_battery

        battery = calibration_battery()
        labels = [s["label"] for s in battery]
        assert labels == [
            "A_black_field",
            "B_centered",
            "C_side1_held",
            "D_side2_held",
            "E_sweep_1_to_2",
            "F_sweep_2_to_1",
            "G_reversal_mid_recording",
            "H_onset_offset",
        ]
        for schedule in battery:
            assert schedule["tick_ms"] == TICK_MS == 20.0  # PLAN §14 outer tick
            assert schedule["errors"], "schedule must not be empty"

    def test_held_stimuli_last_at_least_two_seconds(self):
        from flypong.vision.calibration import calibration_battery

        by_label = {s["label"]: s for s in calibration_battery()}
        for label in ("B_centered", "C_side1_held", "D_side2_held"):
            ticks = len(by_label[label]["errors"])
            assert ticks * 20.0 >= 2_000.0  # >= 2 s held (PLAN §19)
        # Held positions are constant and at the documented errors.
        assert set(by_label["B_centered"]["errors"]) == {0.0}
        assert set(by_label["C_side1_held"]["errors"]) == {-1.0}
        assert set(by_label["D_side2_held"]["errors"]) == {+1.0}

    def test_black_field_and_sweeps(self):
        from flypong.vision.calibration import calibration_battery

        by_label = {s["label"]: s for s in calibration_battery()}
        assert all(e is None for e in by_label["A_black_field"]["errors"])
        sweep = by_label["E_sweep_1_to_2"]["errors"]
        assert sweep[0] == pytest.approx(-1.0) and sweep[-1] == pytest.approx(1.0)
        assert all(a < b for a, b in zip(sweep, sweep[1:]))  # monotone drift
        back = by_label["F_sweep_2_to_1"]["errors"]
        assert back[0] == pytest.approx(1.0) and back[-1] == pytest.approx(-1.0)
        # Reversal: monotone up then monotone down (sudden mid-recording turn).
        rev = by_label["G_reversal_mid_recording"]["errors"]
        half = len(rev) // 2
        assert all(a < b for a, b in zip(rev[:half], rev[1 : half + 1]))
        assert all(a > b for a, b in zip(rev[half:], rev[half + 1 :]))
        # Onset/offset: black, held (no drift), black again.
        onset = by_label["H_onset_offset"]["errors"]
        assert onset[0] is None and onset[-1] is None
        held = [e for e in onset if e is not None]
        assert set(held) == {0.5}

    def test_battery_is_deterministic(self):
        from flypong.vision.calibration import calibration_battery

        a = calibration_battery()
        b = calibration_battery()
        assert a == b


# ---------------------------------------------------------------------------
# real-map integration (slow): rebuilds the frozen map from raw MaleCNS data
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_map(tmp_path_factory) -> Path:
    """Rebuild the real frozen map from raw MaleCNS data (one stream per run)."""
    out = tmp_path_factory.mktemp("real") / "visual_input_map.parquet"
    build_visual_input_map(METADATA_PARQUET, out)
    return out


@pytest.mark.slow
@pytest.mark.skipif(
    not METADATA_PARQUET.is_file() or not RAW_EDGES.is_file(),
    reason="real MaleCNS raw/processed data not present",
)
class TestRealVisualInputMap:
    def test_photoreceptor_counts_match_annotations(self, real_map):
        meta = pl.read_parquet(METADATA_PARQUET)
        types = meta["type"].to_list()
        expected = {k: types.count(k) for k in ("R1-R6", "R8p", "R8y")}
        assert expected == {"R1-R6": 3_377, "R8p": 330, "R8y": 481}

        frame = pl.read_parquet(real_map)
        assert frame.height == sum(expected.values()) == 4_188
        got = {
            k: frame.filter(pl.col("kind") == k).height for k in expected
        }
        assert got == expected

    def test_wing_reference_counts(self, real_map):
        # PLAN §17 Option A verification: our adapted mapping must reproduce
        # WING's published wired counts (3,335 R1-R6 + 811 R8).
        frame = pl.read_parquet(real_map)
        wired = frame.filter(pl.col("wired"))
        r16 = int((wired["kind"] == "R1-R6").sum())
        r8 = int(wired["kind"].is_in(["R8p", "R8y"]).sum())
        assert r16 == WING_R16_MAPPED
        assert r8 == WING_R8_MAPPED
        # The 42 unmapped R1-R6 are exactly WING's anchor-less photoreceptors.
        unwired = frame.filter(~pl.col("wired"))
        assert unwired.height == 42
        assert (unwired["kind"] == "R1-R6").all()

    def test_map_integrity(self, real_map):
        frame = pl.read_parquet(real_map)
        assert frame.schema["node_index"] == pl.UInt32
        assert frame.schema["body_id"] == pl.UInt64
        nodes = frame["node_index"].to_numpy()
        assert np.all(np.diff(nodes) > 0)
        assert nodes.min() >= 0 and nodes.max() < 166_700
        wired = frame.filter(pl.col("wired"))
        vf = wired["vf_x"].to_numpy()
        assert np.all(np.isfinite(vf)) and vf.min() >= -1.0 and vf.max() <= 1.0
        eyes = set(wired["eye"].unique().to_list())
        assert eyes == {"L", "R"}
        assert wired["hex1"].is_finite().all() and wired["hex2"].is_finite().all()

    def test_encode_separation(self, real_map):
        retina = Retina(real_map)
        assert retina.n_driven == WING_R16_MAPPED

        def effective_intensity(ret: Retina, values: np.ndarray) -> np.ndarray:
            """Invert the frozen polarity transform (Stage 5, §18) back to the
            filtered target intensity f in [0, 1] so the retinotopy asserts
            below hold under EITHER encoder polarity.

            bright_target:      values = f * input_gain
            dark_on_background: values = (background_drive − contrast_gain * f)
                                  * input_gain
            (config/vision.yaml FROZEN winner: dark_on_background, drive 12x12
            — docs/DECISIONS.md; Revision 2.2 visual-pathway readout.)
            """
            v = np.asarray(values, dtype=np.float64) / float(ret.input_gain)
            if ret.target_polarity == "dark_on_background":
                return (float(ret.background_drive) - v) / float(ret.contrast_gain)
            return v

        def dominant(e: float) -> tuple[np.ndarray, np.ndarray]:
            retina.reset()
            intensity = None
            for _ in range(11):  # settle the 30 ms low-pass
                _, values = retina.encode(e, dt_ms=20.0)
            intensity = effective_intensity(retina, values)
            mask = intensity > 0.5 * intensity.max()
            return mask, intensity

        mid_mask, _ = dominant(0.0)
        assert float(np.abs(retina.vf_x[mid_mask]).mean()) < 0.1
        assert float(retina.vf_x[mid_mask].std()) < 0.1

        plus_mask, plus = dominant(+0.75)
        minus_mask, minus = dominant(-0.75)
        assert float(retina.vf_x[plus_mask].mean()) > 0.5
        assert float(retina.vf_x[minus_mask].mean()) < -0.5
        assert not (plus_mask & minus_mask).any()  # opposite ends, no overlap
        # Negligible cross-drive at the opposite peak.
        assert plus[int(np.argmax(minus))] < 0.05 * plus.max()
        assert minus[int(np.argmax(plus))] < 0.05 * minus.max()

    def test_frozen_artifact_matches_manifest_pin(self, real_map):
        if not (REAL_MAP.is_file() and MANIFEST.is_file()):
            pytest.skip("frozen artifact/manifest not present")
        manifest = json.loads(MANIFEST.read_text())
        pin = manifest.get("visual_input_map")
        assert pin is not None and pin["frozen"] is True
        digest = hashlib.sha256(REAL_MAP.read_bytes()).hexdigest()
        assert digest == pin["sha256"]
        frame = pl.read_parquet(REAL_MAP)
        assert frame.height == pin["rows"]
