"""Stage 1 tests: all config YAMLs load and frozen defaults hold (PLAN §57)."""

import pytest

from flypong import config

ALL_CONFIG_NAMES = ["graph", "brain", "vision", "decoder", "pong"]


@pytest.mark.parametrize("name", ALL_CONFIG_NAMES)
def test_yaml_loads(name):
    data = config.load_yaml(name)
    assert isinstance(data, dict)
    assert len(data) > 0


@pytest.mark.parametrize("name", ALL_CONFIG_NAMES)
def test_load_config_attribute_access(name):
    cfg = config.load_config(name)
    assert len(cfg) == len(config.load_yaml(name))
    # Mapping interface and attribute access agree on the first key.
    first_key = next(iter(cfg))
    assert getattr(cfg, first_key) == cfg[first_key]


def test_pong_frozen_defaults():
    pong = config.load_yaml("pong")
    expected = {
        "court_x": [-1.0, 1.0],
        "court_y": [-0.75, 0.75],
        "left_paddle_x": -0.92,
        "right_paddle_x": 0.92,
        "paddle_height": 0.28,
        "paddle_width": 0.03,
        "ball_radius": 0.025,
        "ball_speed_x_units_per_s": 0.75,
        "serve_vy_range": [-0.35, 0.35],
        "paddle_max_speed_units_per_s": 0.9,
        "impact_gain": 0.5,
        "outer_dt_s": 0.02,
        "game_hz": 50,
        "serve_policy": "alternate",
        "target_score": 5,
        "game_seed": 42,
        "brain_a_seed": 1001,
        "brain_b_seed": 2001,
    }
    for key, value in expected.items():
        assert pong[key] == value, f"pong.{key} drifted from frozen default"
    # Serve vertical-velocity range must be nonzero (PLAN §27).
    lo, hi = pong["serve_vy_range"]
    assert lo < hi


def test_brain_transmitter_signs_exact():
    brain = config.load_yaml("brain")
    assert brain["transmitter_signs"] == {
        "acetylcholine": 1.0,
        "gaba": -1.0,
        "histamine": -1.0,
        "glutamate": -1.0,
        "unknown": 1.0,
    }


def test_brain_frozen_policy_fields():
    brain = config.load_yaml("brain")
    # Frozen before Stage 3 per PLAN §10.1 and the Stage 1 task.
    assert brain["input_drive_form"] == "injected_current"
    assert brain["dt_ms"] == 0.1


def test_graph_frozen_defaults():
    graph = config.load_yaml("graph")
    assert graph["dataset"] == "MaleCNS v1.0"
    assert graph["raw_dir"] == "data/raw"
    assert graph["processed_dir"] == "data/processed"
    assert graph["minimum_synapse_count"] == 5
    # §10.1 decision, frozen by the orchestrator.
    assert graph["weight_magnitude_policy"] == "log1p"


def test_vision_matches_plan_example():
    # PLAN §18 example constants (mapping, geometry, low-pass) plus the FROZEN
    # Stage 5/6 calibration winner (dark_on_background, drive 12x12; chosen
    # only from the fixed calibration batteries — see config/vision.yaml and
    # docs/DECISIONS.md; Revision 2.2 visual-pathway readout).
    vision = config.load_yaml("vision")
    assert vision == {
        "image_width": 128,
        "image_height": 64,
        "target_sigma_px": 3.0,
        "input_lowpass_ms": 30,
        "view_span": 0.75,
        "eye_axis": "axial_cartesian",
        "eye_side_source": "root_side",
        "left_viewport_span": 0.60,
        "right_viewport_offset": 0.40,
        "right_eye_mirrored": True,
        "r8_included": True,
        "driven_kinds": ["R1-R6"],
        "target_polarity": "dark_on_background",
        "background_drive": 12.0,
        "contrast_gain": 12.0,
    }


def test_decoder_defaults():
    decoder = config.load_yaml("decoder")
    assert decoder["smoothing_ms"] == 150
    # FROZEN Stage 6 values (2026-09-13, drive 12x12 screen on the visual
    # candidate population; Revision 2.2 — see docs/DECISIONS.md).
    assert decoder["center_bias"] == pytest.approx(-0.420168, abs=1e-6)
    assert decoder["response_scale"] == pytest.approx(1.161064, abs=1e-6)
    assert decoder["decoder_neurons_file"] == "data/processed/decoder_neurons.json"
    assert decoder["action_clip"] == 1.0


def test_load_yaml_missing_file_message():
    with pytest.raises(FileNotFoundError) as excinfo:
        config.load_yaml("does_not_exist")
    assert "config file not found" in str(excinfo.value)
