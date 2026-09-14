# Fly Pong

Two simulations of the fly (Drosophila) MaleCNS connectome are playing Pong
against each other. Neither was trained on Pong.

> A Pong ball becomes a visual stimulus.
> The stimulus goes through a fly connectome simulation.
> A bilateral neural signal moves a paddle.
> Do that twice. Let the two paddles play each other.

## What it is

Fly Pong runs two independent dynamic simulations over a shared MaleCNS-derived
anatomical connectivity graph. Each player receives a simplified egocentric
visual representation of the Pong ball. Modeled neural activity propagates
through fixed connectome weights, and a fixed bilateral rate decoder over
connectome neurons is converted into paddle velocity. There is no reinforcement
learning, no Pong training, no reward signal, and no direct game-state controller.

The anatomical connectivity is reconstructed biological data. The neural
dynamics, visual encoding, and game-control readout are engineered modeling
choices. This project should not be interpreted as a validated simulation of a
living fruit fly understanding or playing Pong.

## Important disclosure: the steering readout is not from descending neurons

The original plan read steering from descending neurons. Under this LIF model
that readout was experimentally refuted: cross-seed correlation 0.059 (chance),
response insensitive to visual drive, starved in the diagnostic subgraph. The
shipped decoder reads a fixed bilateral population of 45 visual-pathway neurons
(28 right / 17 left, 1–2 synapses behind the retina), frozen from calibration
batteries before any Pong was run. Evidence: `docs/DECISIONS.md`. The decoder
still sees connectome neural activity only — never ball or paddle coordinates.

## What is biologically real vs. engineered

Biologically real (MaleCNS v1.0, Janelia FlyEM):

- The wiring: 166,700 neurons, 6,242,118 directed connections (>= 5 synapses,
  confidence >= 0.5) — the full whole-CNS connectome, not a subgraph.
- Neurotransmitter signs per connection (excitatory/inhibitory policy).
- The retinotopic photoreceptor layout (WING-adapted mapping).

Engineered approximations (transparent, frozen before any Pong):

- LIF point-neuron dynamics: no morphology, current-based synapses, snap-to-rest.
- Poisson background drive 150 Hz x gain 4 — the calibration neural baseline.
- Visual stimulus: 128x64 egocentric dark-spot-on-background (12.0/12.0), 30 ms lowpass.
- Steering decoder: which neurons, center bias -0.420, scale 1.161, 150 ms
  smoothing — frozen from calibration batteries, never from Pong outcomes.

## Requirements

macOS on Apple Silicon (developed on an M2 with 8 GB RAM); Python 3.11+; ~2 GB
disk for the MaleCNS download plus processed arrays. No cloud compute, no GPU,
no website — everything runs locally.

## Running it

Install and prepare data (one-time; downloads ~1.1 GB, verifies SHA-256):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/prepare_data.py --min-synapses 5
python scripts/benchmark_graph.py
```

Calibration is frozen in `config/`; re-running the calibrate scripts only
regenerates audit batteries — shipped values are never tuned on match outcomes.

Play (offline simulation, then replay the recording):

```bash
python scripts/run_v0.py --game-seed 42 --brain-seed 1001 --record
python scripts/run_v1.py --game-seed 42 --brain-a-seed 1001 --brain-b-seed 2001 --target-score 5 --record
python scripts/render_run.py runs/<run_id>
```

Stage 7 rectangle test (target -> visual pathway -> decoder -> rectangle):
replay the saved run with `--play` (recorded data only, no simulation):

```bash
python scripts/rectangle_test.py runs/rectangle_20260913_194436 --play
```

## Reading a run directory

Every run writes `runs/<timestamp>_<name>/`:

- `summary.json` — scores, hits, misses, ticks, simulated vs wall time, blackout.
- `ticks.npz` — per-tick arrays (ball, paddles, actions, decoder rates, scores).
- `config.json` — full effective configuration and all seeds.
- `provenance.json` — dataset version, file SHA-256 hashes, packages, machine.
- `sampled_activity.npz` (optional) — bounded sample of neural activity.

## Results

Results live in run artifacts: read `runs/<run_id>/summary.json`.

- Stage 7 rectangle test (passed): r = +0.616 correct sign; blackout control
  ratio 0.39 (criterion < 0.5). Artifact: `runs/rectangle_20260913_194436/summary.json`.
- V0 acceptance (PLAN §32) and §33 blackout twin: 3,000 ticks (60.0 s simulated);
  normal run hits=4, misses=14, serves=15 (`runs/20260913_200130_v0_normal`);
  blackout twin hits=2, misses=17, serves=18 (`runs/20260913_200130_v0_blackout`).
  Directional signal r = +0.171 (p = 8e-19), closed-loop error reduction
  r = -0.560 (p = 1e-95); bit-identical determinism confirmed across seeds
  42/1001 (`runs/20260913_211607_v0_normal_rerun`, SHA-256 `5bf0ff1f...`).
  Full machine-readable report: `docs/v0_acceptance_report.json`.
- V1 first full match (final score, rally statistics): final score Fly A 3 — 5 Fly B
  (winner Fly B); 3 hits, 8 misses, 9 serves across 973 ticks (19.46 s simulated,
  1,386.7 s wall clock); both flies driven by independent brain states on the
  single MaleCNS connectome with action correlation 0.0019 (`runs/20260913_211614_v1/summary.json`).
  Spectator replay verified via `scripts/render_run.py`.

## Scientific findings

Under this LIF model, the connectome's descending output neurons did not carry
a decodable sustained position signal: cross-seed correlation 0.059 (chance),
no growth when visual drive was raised 8x, exactly zero in the diagnostic
subgraph. Visual-circuit neurons 1–2 hops behind the lamina carried the same
signal at correlation 0.995, so the frozen steering decoder reads them instead.
A finding about the model (point-neuron dynamics), not the connectome.
Evidence: `docs/DECISIONS.md`.

## License and attribution

Code is MIT (see `LICENSE`); third-party lineage and dataset credits are in
`THIRD_PARTY.md`. The retinal mapping is adapted from WING
(`jaredpalmer/fly-dating-app`, MIT via the `nftechie/stonkfly` lineage). The
MaleCNS dataset is the Janelia FlyEM male CNS connectome v1.0 (CC BY 4.0).
