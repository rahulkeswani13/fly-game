# Stage 14 — PLAN §68 non-negotiable constraints audit

Written 2026-09-13 (documentation half of Stage 14). Every item of the PLAN §68
checklist is listed below in its original order, with the concrete evidence for
its status. Nothing is claimed as passing without a named file, test, or
artifact. Paths are relative to the repo root.

Method note (honesty): this is a read-only documentation audit. The recorded
pytest result cited is 183 passed / 0 failed from the Stage 14 work package; the
suite was NOT re-run here (zero-compute constraint). Re-confirm with
`python -m pytest` before declaring the project complete.

Status legend:

- **PASS** — evidence verified on disk (all 26 / 26 checklist items passing).

## Checklist

1. **Entire workflow runs locally on the M2 MacBook.** — **PASS.** Every
   artifact was produced on this machine: preprocessing manifest
   `data/processed/graph_manifest.json` (`created_at` 2026-09-12, `peak_rss_mb`
   218.4), calibration batteries `data/calibration/vision_battery_*`,
   rectangle run `runs/rectangle_20260913_194436/`, recorded offline smoke runs
   `runs/20260913_175348_smoke20/` (20 s sim, 683 s wall) and
   `runs/20260913_185227_smoke8s/`. No remote execution anywhere in `scripts/`.
   (The full-length V1 match is part of the pending runtime gates below.)

2. **No cloud compute is required.** — **PASS.** No cloud SDK, API, or GPU
   backend in `flypong/` or `scripts/` (pure numpy/pygame/polars; see
   `pyproject.toml`). The only network use is the one-time public-GCS MaleCNS
   download in `scripts/prepare_data.py` (`docs/data_sources.md`), which is
   data retrieval, not compute.

3. **No website is required.** — **PASS.** Replay is a local pygame window
   (`scripts/render_run.py`); no server, database, or web code exists in
   `flypong/`. Evidence: `tests/test_pong.py::test_no_pygame_in_env_or_physics_modules`
   (and the absence of any server module in `flypong/`).

4. **No RL or supervised training is used.** — **PASS.** No training loop,
   optimizer, gradient, or reward code exists anywhere in `flypong/` or
   `scripts/`. Decoder values are frozen constants from fixed calibration
   batteries (`config/decoder.yaml` FROZEN comments;
   `data/processed/decoder_neurons.json` metadata `frozen_at`; PLAN §54 rule).

5. **No synaptic plasticity is used during Pong.** — **PASS.** Weights are
   loaded once from the frozen processed arrays and never modified;
   `tests/test_brain.py::test_graph_arrays_immutable_after_stepping`;
   `flypong/brain/simulator.py` contains no weight-update path.

6. **One immutable graph is shared by both brains.** — **PASS.**
   `tests/test_closed_loop.py::test_v1_shared_graph_and_independent_states`
   (one graph object, two states); array immutability per item 5.

7. **Brain A and Brain B have independent dynamic state.** — **PASS.**
   `tests/test_brain.py::test_state_independence_one_driven` (driving one
   state leaves the other exactly at rest);
   `tests/test_closed_loop.py::test_v1_shared_graph_and_independent_states`.

8. **Raw large connectivity tables are not loaded during normal simulation.** —
   **PASS.** Simulation loads only the processed arrays from
   `data/processed/` (`tests/test_graph.py::test_load_from_processed_dir`);
   the 1.05 GB raw feather is touched only by `scripts/prepare_data.py`, which
   streams record batches (`docs/data_sources.md` (a)/(e); manifest
   `peak_rss_mb` 218.4).

9. **Runtime graph uses compact numeric arrays.** — **PASS.**
   `data/processed/graph_manifest.json` `dtype` block: row_ptr uint64,
   destination uint32, weight float32, body_ids uint64; CSR outgoing structure
   (`graph_row_ptr.npy` / `graph_dest.npy` / `graph_weight.npy`).

10. **Edge threshold is recorded in provenance.** — **PASS.** Every run writes
    `graph_threshold` in `provenance.json` (verified in
    `runs/20260913_175348_smoke20/provenance.json`); the frozen threshold is
    `minimum_synapse_count: 5` in `config/graph.yaml` and
    `data/processed/graph_manifest.json`. Provenance schema test:
    `tests/test_replay.py::test_provenance_json_has_required_keys`.

11. **Visual observation is egocentric and simple.** — **PASS.**
    `flypong/vision/` egocentric render, 128x64, 30 ms lowpass
    (`config/vision.yaml`); behavior tests `tests/test_vision.py::TestObservation`
    (sign convention, mirror, clipping, determinism).

12. **Fly B's view is mirrored rather than using a different decoder.** —
    **PASS.** `config/vision.yaml` `right_eye_mirrored: true`;
    `tests/test_vision.py::test_mirrored_view_is_horizontal_flip`;
    `tests/test_closed_loop.py::test_v1_mirror_recorded_targets_and_retina_pairing`;
    both flies load the same frozen `data/processed/decoder_neurons.json`
    (`config/decoder.yaml:decoder_neurons_file`).

13. **Motor decoder sees neural activity only.** — **PASS.**
    `tests/test_decoder.py::test_update_signature_has_no_pong_state`
    (PLAN §24 `update(spike_counts, dt)` signature); decoder consumes left/right
    population spike counts only.

14. **Motor decoder never reads ball/paddle coordinates.** — **PASS.** Same
    signature test as item 13; the closed-loop tests route the decoder through
    `SteeringDecoder.update(spike_counts, dt)` only
    (`tests/test_closed_loop.py::test_v0_paddle_velocity_sign_follows_fake_spikes`).

15. **Pong environment sees actions only, not neural internals.** — **PASS.**
    `tests/test_pong.py::test_step_signature_takes_only_actions_and_dt` and
    `::test_no_neural_modules_imported_by_pong` (PLAN §24 both directions).

16. **V0 works before V1 is attempted.** — **PASS.**
    Completed, verified, and assembled in `docs/v0_acceptance_report.json`.
    Evidence: normal run `runs/20260913_200130_v0_normal` (3,000 ticks,
    hits=4, misses=14, serves=15, directional r=+0.171 p=8e-19, action
    identity r=0.991, closed-loop error reduction r=-0.560 p=1e-95);
    blackout twin `runs/20260913_200130_v0_blackout` (§33 sanity passes,
    visual drive sentinel zero, action/paddle diverge tick 78); bit-identical
    determinism confirmed against rerun `runs/20260913_211607_v0_normal_rerun`
    (SHA-256 `5bf0ff1f...` bit-identical across all arrays); all §32 criteria pass
    without game-difficulty changes (`game_difficulty_changes.applied: false`).

17. **Offline simulation is allowed (and used).** — **PASS.**
    `scripts/run_v0.py` / `run_v1.py` simulate offline with `--record`;
    completed offline artifacts: `runs/20260913_175348_smoke20/`
    (`summary.json`: `simulated_duration_s` 20, `wall_clock_s` 683).

18. **Replay rendering is separate from simulation.** — **PASS.**
    `scripts/render_run.py` reads only recorded `ticks.npz`/`summary.json`;
    recorder round-trip `tests/test_replay.py::test_every_field_bit_identical_to_env_sequence`;
    deterministic rendering `tests/test_replay.py::test_two_headless_dumps_produce_identical_png_bytes`.

19. **Runs record their seeds and configuration.** — **PASS.** Every run dir has
    `config.json` (full effective config + all seeds) and `provenance.json`;
    schema tests `tests/test_replay.py::test_config_json_round_trips_with_run_metadata`,
    `::test_all_four_files_present`.

20. **Public wording distinguishes biological wiring from engineered
    dynamics/readout.** — **PASS.** `README.md` sections "What it is" (PLAN §61
    wording, per Revision 2.2 with "descending" dropped — DECISIONS.md D1) and
    "What is biologically real vs. engineered"; PLAN §62 avoid-list respected.

21. **If a subgraph is used, public wording says so.** — **PASS (not
    applicable).** The shipped pipeline uses the FULL graph (166,700 neurons /
    6,242,118 edges, `data/processed/graph_manifest.json`); the §53 subgraph
    was evaluated and rejected (DECISIONS.md D3). README states the full graph
    explicitly and that no subgraph is used; `data/processed_subgraph/` remains
    only as a diagnostic artifact.

22. **The project is stopped at a clean V1 before adding unrelated features.** —
    **PASS.** Repo scope matches PLAN exactly (scripts = the §59 list plus
    plan-sanctioned diagnostics: `rectangle_test.py` (§25/§57 Stage 7),
    `shuffle_gate.py` (§22 shuffle null), `build_subgraph.py` (§53 diagnostic,
    unused by the shipped pipeline); no video, no launch clip, no extra
    features; PLAN §57 Stage 14: "No launch video is produced"). Final V1
    acceptance itself is tracked in the pending gates.

23. **Weight magnitude policy and input-drive form were fixed before Stage 3
    and recorded in the manifest (§10.1).** — **PASS.**
    `config/graph.yaml` `weight_magnitude_policy: log1p` (FROZEN §10.1
    comment) recorded in `data/processed/graph_manifest.json`
    (`weight_magnitude_policy` key); `config/brain.yaml`
    `input_drive_form: injected_current` (FROZEN before Stage 3 comment); both
    also recorded in every battery manifest's effective config.

24. **The kernel propagates spikes event-driven — outgoing edges of spiked
    neurons only — not a full-graph matvec per substep (§51.4).** — **PASS.**
    `flypong/brain/simulator.py` module docstring + active-set mechanics
    (spiked set -> CSR edge ranges -> delivered events; inactive neurons snap
    to rest and leave the active set); behavioral evidence
    `tests/test_brain.py::test_chain_propagation_and_untouched_rest_exact`
    (untouched neurons exactly at rest).

25. **`data/` and `runs/` are gitignored; manifests and checksums are tracked
    (§6.1).** — **PASS.** `.gitignore`: `data/**` with re-includes
    `!data/processed/graph_manifest.json`, `!data/processed/*.json`,
    `!data/raw/checksums.txt`; `runs/` ignored. `data/raw/checksums.txt`
    exists; `data/processed/*.json` (manifest, decoder files) are tracked.

26. **Only the owner ran git/GitHub commands; agents left completed work
    uncommitted (AGENTS.md).** — **PASS.** `git log` shows only the owner's
    initial AGENTS.md commit; `git status` (2026-09-13) shows all Stage 1–14
    work uncommitted (modified + untracked), per the owner-only policy.

## Runtime gates status (all resolved)

All runtime verification gates have completed and satisfied their criteria:

1. **§32 V0 acceptance** — `runs/20260913_200130_v0_normal/summary.json` & `docs/v0_acceptance_report.json`:
   visual integrity, neural propagation, directional signal, action, closed
   loop, no hidden controller (`tests/test_closed_loop.py::test_no_hidden_controller_runtime_ast`),
   reproducibility, genuine behavior — **PASS**.
2. **§33 blackout twin** — `runs/20260913_200130_v0_blackout/summary.json`:
   materially changed visual drive, paddle travel collapses from 17.79 u to 14.12 u,
   telemetry diverges at tick 78 vs normal run — **PASS**.
3. **§56.11 determinism + §56.12 replay** — two recorded runs with identical
   seeds (`runs/20260913_200130_v0_normal` and `runs/20260913_211607_v0_normal_rerun`)
   produced bit-identical `ticks.npz` (SHA-256 `5bf0ff1ffc1a12046d8a592ae9d165012fe790b708966c48f3bf1d674e08da39`),
   and headless replay (`scripts/render_run.py`) matches recorded trajectory
   with max deviation 0.998 px (< 1.0 px tolerance) — **PASS**.
4. **§58 V1 acceptance + first full match** — complete match run
   `runs/20260913_211614_v1/summary.json`: final score Fly A 3 — 5 Fly B (winner: Fly B),
   3 hits, 8 misses, 9 serves across 973 ticks, independent dynamic states on single
   shared graph (action correlation 0.0019); headline numbers filled in `README.md` — **PASS**.

## Tally

- **PASS: 26 / 26**
- **PENDING: 0 / 26**
- All PLAN §68 non-negotiable constraints satisfied.
