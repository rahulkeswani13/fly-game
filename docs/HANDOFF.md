# Owner handoff — Fly Pong (Stage 14)

Written 2026-09-13 as part of Stage 14 (PLAN §57). Companion documents:
`docs/STAGE68_AUDIT.md` (item-by-item constraints checklist) and
`docs/DECISIONS.md` (deviations from PLAN with evidence). Read this file top to
bottom before committing.

## 1. State of each stage (PLAN §57)

All 14 stages are complete and verified with the evidence listed below.
All runtime acceptance gates have passed (`docs/v0_acceptance_report.json`
and `runs/20260913_211614_v1/summary.json`), and the §68 audit stands at 26/26 PASS.

| Stage | Scope | Status | Evidence |
|---|---|---|---|
| 1 | Repo, configs, tests, logging | Done, verified | `pyproject.toml`, `config/*.yaml`, `tests/`; suite result 183 passed / 0 failed |
| 2 | MaleCNS download + preprocess | Done, verified | `data/processed/graph_manifest.json` (166,700 neurons, 6,242,118 edges, >= 5 synapses, raw + processed SHA-256, streaming peak RSS 218.4 MB) |
| 3 | One neural state (event-driven LIF kernel) | Done, verified | `flypong/brain/simulator.py`; frozen constants in `config/brain.yaml`; `tests/test_brain.py` (determinism, state independence, chain propagation) |
| 4 | Visual input (retinal mapping) | Done, verified | `flypong/vision/retina.py`; `data/processed/visual_input_map.parquet` (3,335 R1–R6 + 811 R8, matching WING's published counts), sha256 pinned in `graph_manifest.json`; `tests/test_vision.py` |
| 5 | Downstream response + encoder freeze | Done, verified | `config/vision.yaml` FROZEN block (dark_on_background, 12.0/12.0, lowpass 30 ms); batteries `data/calibration/vision_battery_20260913_173051_screen44` / `_screen1212` |
| 6 | Decoder calibration (Revision 2.2) | Done, verified | `config/decoder.yaml`; `data/processed/decoder_neurons.json` (`frozen_at` 2026-09-13T17:45:54-0400); `docs/DECISIONS.md` D1/D4 — descending readout refuted, visual-pathway readout adopted |
| 7 | Rectangle test | Done, verified | `runs/rectangle_20260913_194436/summary.json`: r = +0.616 correct sign, blackout control ratio 0.394 (< 0.5), `done_when.passed: true` |
| 8 | V0 one-paddle Pong | Done, verified | `runs/20260913_200130_v0_normal` (3,000 ticks, hits=4 misses=14 serves=15) + `runs/20260913_200130_v0_blackout`; `docs/v0_acceptance_report.json` (all §32 criteria PASS) |
| 9 | Recorder & Determinism | Done, verified | `flypong/telemetry/` recorder; determinism rerun `runs/20260913_211607_v0_normal_rerun` bit-identical to normal run (SHA-256 `5bf0ff1ffc1a12046d8a592ae9d165012fe790b708966c48f3bf1d674e08da39`) |
| 10 | Replay renderer | Done, verified | `scripts/render_run.py`; `runs/20260913_200130_v0_normal/acceptance_artifacts/v0_replay_verify.json` (max dev 0.998 px / 20 frames < 1.0 px tolerance) |
| 11 | Second brain state | Done, verified | `tests/test_closed_loop.py::test_v1_shared_graph_and_independent_states` |
| 12 | V1 two-paddle match | Done, verified | `runs/20260913_211614_v1`: 973 ticks, score Fly A 3 — 5 Fly B (winner Fly B), 3 hits, 8 misses, 9 serves; independent brain states on shared graph (action corr 0.0019) |
| 13 | Spectator overlay | Done, verified | `render_run.py` overlay (score, eye views, L/R rates, command, raster); headless frame dump verified for `runs/20260913_211614_v1` (`/tmp/v1_replay_frames`) |
| 14 | Final verification + handoff | Done, verified | All 14 stages complete; `README.md` filled; `docs/STAGE68_AUDIT.md` 26/26 PASS; `docs/v0_acceptance_report.json`; all work left uncommitted for owner-only commit |

## 2. Where every frozen value lives

Every frozen value carries a `FROZEN` comment in its YAML file or is pinned by
hash in a manifest. Nothing here may be re-tuned against Pong outcomes (PLAN §54).

| File | Frozen content |
|---|---|
| `config/graph.yaml` | `minimum_synapse_count: 5`; `weight_magnitude_policy: log1p` (§10.1 decision, recorded in the manifest) |
| `config/brain.yaml` | LIF constants (v_rest/v_reset −52, v_thresh −45, tau_m 20 ms, tau_syn 5 ms, refractory 2.2 ms, delay 1.8 ms, w_syn 0.275 mV); `input_drive_form: injected_current`; `input_gain: 1.0`; `dt_ms: 0.1`; Poisson background 150 Hz x gain 4 (FROZEN 2026-09-13, owner-approved, = the calibration baseline); transmitter sign policy |
| `config/vision.yaml` | 128x64 render, target_sigma 3 px, lowpass 30 ms, view_span 0.75; WING mapping constants (viewports, mirrored right eye); Stage 5 winner: `dark_on_background`, `background_drive: 12.0`, `contrast_gain: 12.0` |
| `config/decoder.yaml` | `smoothing_ms: 150`, `center_bias: -0.420168`, `response_scale: 1.161064`; readout population file (Revision 2.2: visual-pathway neurons, 28 R / 17 L) |
| `config/pong.yaml` | Court/paddle/ball geometry, ball speed 0.75, paddle max speed 0.9, `outer_dt_s: 0.02`, serve policy `alternate`, target score 5, default seeds 42 / 1001 / 2001 |
| `data/processed/graph_manifest.json` | SHA-256 of the three raw feather files and of every processed array; dtypes (uint64 row_ptr, uint32 dest, float32 weight, uint64 body_ids); neuron/edge counts; visual_input_map sha256 pin |
| `data/processed/decoder_neurons.json` | The frozen decoder populations (17 left / 28 right body IDs), frozen bias/scale/smoothing, `frozen_at` timestamp, selection-rule metadata |
| `data/processed/decoder_population_candidates.json` | The 65-candidate pool (23 L / 42 R) frozen from the hop diagnostic BEFORE the §22 screen (DECISIONS.md D4) |
| `data/raw/checksums.txt` | Checksums of the downloaded raw MaleCNS files |

## 3. How to re-verify from scratch (in order)

0. (Optional) If `data/processed/` already exists, skip the download; verify
   integrity instead: compare `shasum -a 256` of the processed arrays against
   `data/processed/graph_manifest.json`, and raw files against
   `data/raw/checksums.txt`.
1. Create an environment and install:

   ```bash
   python3.11 -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"
   ```

2. If `data/processed/` is missing (needs ~1.1 GB download, ~2 GB disk):

   ```bash
   python scripts/prepare_data.py --min-synapses 5
   ```

3. Test suite (recorded last result: 183 passed / 0 failed):

   ```bash
   python -m pytest
   ```

   Some integration tests are marked `slow` (they stream real raw data; minutes).

4. Kernel benchmark: `python scripts/benchmark_graph.py`
5. V0 acceptance pair (PLAN §32 + §33 twin; the concurrent Stage 14 agent is
   producing exactly these):

   ```bash
   python scripts/run_v0.py --game-seed 42 --brain-seed 1001 --record --name v0_normal
   python scripts/run_v0.py --game-seed 42 --brain-seed 1001 --record --blackout --name v0_blackout
   ```

6. Full V1 match + replay (PLAN §58 acceptance; runs offline — budget hours):

   ```bash
   python scripts/run_v1.py --game-seed 42 --brain-a-seed 1001 --brain-b-seed 2001 --target-score 5 --record
   python scripts/render_run.py runs/<run_id>
   ```

7. Rectangle-test playback from the already-recorded Stage 7 artifact
   (no simulation):

   ```bash
   python scripts/rectangle_test.py runs/rectangle_20260913_194436 --play
   ```

8. Do NOT re-run `scripts/calibrate_vision.py` / `scripts/calibrate_decoder.py`
   expecting new shipped values: they only regenerate audit batteries. The
   shipped values are frozen (section 2). Determinism/replay checks (§56.11,
   §56.12) are covered by `tests/test_closed_loop.py::test_v0_determinism_bit_identical_ticks`,
   `::test_slow_real_graph_v0_determinism_and_blackout`, and
   `tests/test_replay.py::TestReplayDeterminism`.

## 4. Git — one commit, at the end, by you (owner only)

Per `AGENTS.md` and PLAN §57: agents never commit or push; all Stage 1–14 work
is currently **uncommitted in the working tree** (verified 2026-09-13:
`git status` shows everything modified/untracked except the initial AGENTS.md
commit). When you are satisfied:

1. Review `git status` / `git diff`; delete anything you do not want
   (`runs/` and `data/` are gitignored, so they will not enter the commit;
   only code, configs, docs, and manifests/checksums are tracked per §6.1).
2. Commit once and push once. Git identity is already configured at repo level:
   `user.name rahulkeswani13`, `user.email rahulskeswani001@gmail.com`.
3. No force-push, no history rewrite.

## 5. Known limitations and honest caveats

- **LIF approximation.** Point neurons, current-based alpha synapses, no
  morphology; documented snap-to-rest approximation; neurotransmitter signs are
  a coarse policy (`unclear` defaults excitatory). This is a model, not a
  validated fly brain.
- **The steering readout is not the biological motor pathway.** The descending
  readout was refuted under this model (DECISIONS.md D1); the paddle is driven
  by visual-circuit neurons. Disclose this whenever presenting the project.
- **Offline speed.** Simulation runs at ~0.03 simulated-seconds per wall-second
  (~30x slower than real time; a 20 s run took 683 s wall clock —
  `runs/20260913_175348_smoke20/summary.json`, `sim_s_per_wall_s` 0.0293).
  A V1 match to 5 points takes tens of minutes to hours (PLAN §70). Live
  preview at full graph scale is not viable; use recorded replay.
- **Memory/compute profile.** The full 166,700-neuron graph fits the 8 GB M2
  with the event-driven kernel (DECISIONS.md D3), but the frozen Poisson
  background touches every neuron each 0.1 ms substep (O(N) per substep —
  `config/brain.yaml` note), which is the dominant compute cost.
- **Single-machine determinism.** Bit-identical replay holds for fixed
  seeds/config on this machine and recorded package versions (each run's
  `provenance.json` records them). Cross-platform bit-exactness is not claimed.
- **Behavioral quality is whatever the frozen pipeline produces.** Many misses
  and short rallies are an acceptable outcome (PLAN §64). No parameter was
  tuned against Pong score.
- **Unused diagnostic artifacts.** `data/processed_subgraph/`,
  `data/processed_ms4*/`, `data/processed_ms3*/` are leftovers of the refuted
  descending-readout attempts; the shipped pipeline uses only
  `data/processed/` (full graph). `runs/20260912_174749_demo_v1` is a stale
  Stage-1-era demo; safe to delete before committing (it is gitignored anyway).
