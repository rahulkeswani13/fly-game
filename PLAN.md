# Fly-vs-Fly Pong — Local-Only Implementation Plan

> **Revision 2 — 2026-09-12.** Reviewed and amended before implementation. Changes: named reuse targets from prior open-source fly-connectome projects (§11), weight-magnitude policy (§10.1), event-driven kernel as default (§51.4), expanded visual calibration battery with held-target and reversal trials (§19), corrected memory analysis (§3.2), neuPrint data-access route (§4), git and dataset hygiene (§6.1), and the project timeline with milestone gates (§70). Sections added in this revision are marked "(added in Revision 2)". Source document: `fly_vs_fly_pong_local_m2_8gb_plan.md`.
>
> **Revision 2.1 — 2026-09-12.** Per owner: no per-stage or per-milestone commits — the owner commits and pushes **once, when the entire project is complete**. The launch video / MP4 deliverable is removed; the local replay window is the final viewing artifact (Stage 14 rewritten; §41, §45, §46, §63 adjusted).
>
> **Revision 2.2 — 2026-09-13.** Owner approved reading the steering signal from visual-pathway neurons (Stage 6 readout deviation from §21) after the descending readout was experimentally refuted; see docs/DECISIONS.md.

**Target machine:** Apple M2 MacBook, 8 GB unified memory  
**Execution model:** entirely local  
**Primary goal:** two independent simulations of a Drosophila MaleCNS connectome control the two paddles in Pong  
**Training:** none  
**Cloud:** none  
**Website:** not required for V0/V1  
**Frontend:** local Pygame-style desktop window plus offline replay/video renderer  
**Optimization priority:** correctness and a genuine visual → connectome → motor → Pong closed loop, not biological completeness or real-time speed

---

## 0. Executive summary for the implementing AI

Build this project in two milestones.

### V0

One fly-connectome simulation controls the left Pong paddle.

The right side is a reflecting wall rather than another agent.

The fly does not know the rules of Pong and is not trained. It receives an egocentric visual representation of the ball, that visual stimulus is injected into visual neurons, activity propagates through a fixed MaleCNS-derived graph, a fixed bilateral descending-neuron readout produces a signed steering value, and that value controls paddle velocity.

The important chain is:

```text
ball relative to paddle
        ↓
egocentric visual stimulus
        ↓
fly visual input
        ↓
MaleCNS connectome simulation
        ↓
left/right descending activity
        ↓
one scalar steering command
        ↓
paddle velocity
        ↓
new ball-relative position
```

### V1

Instantiate a second independent dynamic state over the **same immutable connectome graph**.

Fly A controls the left paddle.

Fly B controls the right paddle.

Both receive their own mirrored egocentric visual view.

Both use the exact same:

- graph
- neural parameters
- visual encoder
- motor decoder
- paddle speed limits
- game rules

They have separate:

- membrane state
- synaptic state
- refractory state
- rate traces
- delayed spike queues if used
- random state if noise is used
- observations

Do **not** load two copies of the graph.

The project does not need to run in real time. If 20 seconds of simulated Pong takes one or several minutes of wall-clock time, save every game/neural tick and render it afterward at 50 or 60 fps.

---

# 1. What this project is — and is not

## 1.1 What it is

A closed-loop demonstration in which actual connectome topology participates between visual input and motor output.

The core claim should be modest:

> Two independent simulations using the MaleCNS connectome control Pong paddles through modeled visual input, fixed neural dynamics, and a fixed descending-neuron readout. Neither agent is trained on Pong.

The interesting part is not that a fly “understands Pong.”

It does not.

The interesting part is whether a biological wiring graph, placed between a simple visual input and a simple steering output, produces enough directional behavior to participate in a game.

## 1.2 What it is not

Do not build any of the following for V0/V1:

- reinforcement learning
- supervised training
- plasticity
- reward signals
- online synaptic updates
- evolutionary search
- lesion experiments
- tournament brackets
- human-vs-fly mode
- personalities
- different “childhoods”
- different rearing histories
- a website
- a cloud backend
- multiplayer
- leaderboards
- WebGL
- WASM
- WebGPU
- 3D fly rendering
- a game-aware hidden controller
- a direct `ball_y -> paddle_y` controller
- a model that is tuned to maximize Pong score

If something above becomes useful later, it is a post-V1 project.

---

# 2. Why no training is required

The fly is not learning Pong.

Pong is deliberately transformed into a simpler task that resembles visual steering.

For each player, define visual error:

```text
error = ball_y - paddle_y
```

That error is not sent directly to the motor decoder.

Instead, it is used to render a small egocentric visual scene.

For example:

```text
ball above paddle
    ↓
bright dot appears on one side of virtual visual field
    ↓
visual neurons receive that stimulus
    ↓
network activity changes
    ↓
bilateral steering readout changes
    ↓
paddle moves
```

If the ball is below the paddle, the stimulus is mirrored.

The fly therefore does not need to learn:

- what a paddle is
- what a point is
- what a score is
- what the rules of Pong are
- how to predict bounce trajectories

It only needs to produce a usable directional response to a moving visual target.

That is the scientific/engineering gamble of the project.

If the fixed network cannot produce any useful directional signal, do not secretly add a trained Pong controller.

Diagnose the visual and neural interface instead.

---

# 3. Hard hardware constraint: M2 + 8 GB

The entire architecture must be designed around:

```text
Apple M2
8 GB unified memory
macOS
local-only
```

The neuron count alone is not the main problem.

The expensive part is the number of graph edges and how those edges are represented in memory.

## 3.1 Strict rules for this machine

Do not use:

```text
NetworkX for runtime simulation
Python object per neuron
Python object per edge
dict per edge
tuple per edge
list of Python tuples for millions of edges
two graph copies
raw pandas DataFrame during simulation
large unbounded spike-history logs
full-neuron rasters for every timestep
```

Prefer:

```text
NumPy arrays
memory-mapped arrays where useful
uint32 graph indices
float32 neural state
compact CSR-style graph storage
one shared immutable graph
bounded telemetry
offline replay
```

## 3.2 Initial graph target

Try to retain approximately the full neuronal population:

```text
~165k neurons
```

but do not begin with every weak directed connection.

Start by retaining only connections with approximately:

```text
synapse_count >= 5
```

The desired first runtime graph is roughly:

```text
165k neurons
3–6 million directed edges
```

The exact number must be measured from the downloaded dataset rather than hard-coded.

If V0 cannot propagate visual information to useful descending outputs at that threshold, loosen gradually:

```text
>= 5 synapses
        ↓
>= 4
        ↓
>= 3
```

Runtime memory is not the binding constraint here (corrected in Revision 2): a 3–6M-edge CSR graph is ~8 bytes per edge ≈ 50 MB, and even the full ~25.6M-edge graph is only ~210 MB at runtime. The 8 GB limit bites during preprocessing (see §9), not during simulation. Keep the staged threshold anyway — weak edges change neural dynamics and preprocessing cost, not runtime RAM.

## 3.3 Why retain neurons but prune weak edges

For the public story, keeping the broad neuronal graph is preferable to arbitrarily selecting a tiny hand-picked “Pong circuit.”

For computation, edge count is the more important pressure point.

The first version should therefore attempt:

```text
many neurons
fewer weak edges
```

rather than:

```text
few neurons
all edges
```

If that still fails, use the explicit fallback strategy later in this document and describe the project honestly as a visual-to-descending MaleCNS subgraph.

---

# 4. Data strategy

Use official MaleCNS v1.0 bulk data sufficient for:

1. neuron annotations
2. neurotransmitter predictions
3. neuron-to-neuron connection weights

Expected raw download is on the order of roughly 1.2 GB for the necessary files.

The implementing AI must verify current filenames and sizes against the official MaleCNS download page before scripting downloads.

Measured dataset scale (MaleCNS v1.0): ~166,700 neurons, ~25.6M directed neuron-to-neuron connections, ~11,700 cell types.

Alternative/fallback access route (added in Revision 2): neuPrint. `male-cns:v1.0` is served at neuprint.janelia.org, and the `neuprint-python` package (token from the neuPrint account page) can export exactly the three tables above without downloading unwanted data products. Prefer static bulk files when available; use neuPrint as the fallback or for targeted queries such as locating photoreceptor and descending-neuron IDs.

Do not download giant data products that are unnecessary for Pong, such as:

- raw EM imagery
- all synapse coordinates
- giant synaptic partner point tables
- large skeleton archives
- per-synapse spatial tables unless specifically required by the chosen visual mapping

Directory layout:

```text
data/
├── raw/
│   ├── annotations...
│   ├── neurotransmitters...
│   └── connectivity...
└── processed/
    ├── graph_row_ptr.npy
    ├── graph_dest.npy
    ├── graph_weight.npy
    ├── body_ids.npy
    ├── neuron_metadata.*
    ├── visual_input_map.*
    ├── decoder_neurons.json
    └── graph_manifest.json
```

---

# 5. Preprocessing must be a separate process

This is critical for 8 GB memory.

Do not:

```text
load raw data
build graph
keep raw DataFrame alive
start simulator
```

Instead:

```text
PROCESS 1: PREPROCESSING

load raw tables
    ↓
validate schema
    ↓
filter neurons
    ↓
filter edges
    ↓
map body IDs to contiguous indices
    ↓
build compact arrays
    ↓
save compact arrays
    ↓
write manifest/checksums
    ↓
exit process

PROCESS 2: SIMULATION

load only compact arrays
    ↓
run V0/V1
```

Once preprocessing succeeds, normal simulation should never need the raw large connectivity table again.

This prevents Arrow/pandas overhead from consuming RAM alongside the simulation.

---

# 6. Repository layout

Use a structure approximately like:

```text
flypong/
│
├── README.md
├── LICENSE
├── THIRD_PARTY.md
├── pyproject.toml
│
├── config/
│   ├── graph.yaml
│   ├── brain.yaml
│   ├── vision.yaml
│   ├── decoder.yaml
│   └── pong.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── flypong/
│   ├── connectome/
│   │   ├── download.py
│   │   ├── preprocess.py
│   │   ├── graph.py
│   │   └── annotations.py
│   │
│   ├── vision/
│   │   ├── observation.py
│   │   ├── retina.py
│   │   └── calibration.py
│   │
│   ├── brain/
│   │   ├── simulator.py
│   │   ├── state.py
│   │   ├── input.py
│   │   ├── decoder.py
│   │   └── output_calibration.py
│   │
│   ├── pong/
│   │   ├── env.py
│   │   ├── physics.py
│   │   └── renderer.py
│   │
│   ├── runtime/
│   │   ├── v0.py
│   │   ├── v1.py
│   │   ├── recorder.py
│   │   └── replay.py
│   │
│   └── telemetry/
│       ├── stats.py
│       └── raster.py
│
├── scripts/
│   ├── prepare_data.py
│   ├── benchmark_graph.py
│   ├── calibrate_vision.py
│   ├── calibrate_decoder.py
│   ├── run_v0.py
│   ├── run_v1.py
│   └── render_run.py
│
├── tests/
│   ├── test_preprocess.py
│   ├── test_graph.py
│   ├── test_vision.py
│   ├── test_brain.py
│   ├── test_decoder.py
│   ├── test_pong.py
│   ├── test_closed_loop.py
│   └── test_replay.py
│
└── runs/
```

Do not add a web frontend directory for V0/V1.

## 6.1 Git hygiene (added in Revision 2)

- `data/raw/`, `data/processed/`, and `runs/` are gitignored. Only code, configs, manifests, checksums, and small calibration outputs belong in git.
- Per `AGENTS.md`: **only the owner runs git/GitHub commands.** Agents never commit or push; all work stays uncommitted in the working tree, and the owner makes a single commit and push when the entire project is complete — no per-stage commits (Revision 2.1).
- Reference repositories are cloned to a scratch directory outside this repository, so borrowed code never enters `fly-game` without a license note.
- No forks of reference repositories; clone and credit.

---

# 7. Graph representation

## 7.1 Body IDs

MaleCNS body IDs must never pass through floating-point storage.

Use:

```text
body_id: uint64
```

Map once to:

```text
node_index: uint32
```

The simulator should operate on contiguous indices:

```text
0 ... N-1
```

Store:

```text
body_ids[node_index] -> original body_id
```

and a mapping used only where needed:

```text
original body_id -> node_index
```

## 7.2 CSR-style outgoing graph

Use arrays such as:

```text
row_ptr[N + 1]   uint32 or uint64 as required
dest[E]          uint32
weight[E]        float32
```

Optionally:

```text
synapse_count[E] uint16/uint32
```

if needed for debugging/provenance.

For presynaptic neuron `i`:

```text
start = row_ptr[i]
end   = row_ptr[i + 1]

dest[start:end]
weight[start:end]
```

This is far more memory-efficient than Python containers.

## 7.3 Static vs dynamic data

Static/shared:

```text
connectivity
edge weights
neuron annotations
visual neuron indices
decoder neuron indices
side/type metadata
```

Dynamic/per-brain:

```text
membrane values
synaptic conductance/current
refractory counters
spike state
delay buffers if used
rate traces
input filters
RNG state
```

---

# 8. Graph preprocessing procedure

Implement `scripts/prepare_data.py`.

It should:

1. verify raw source files exist
2. print source file sizes
3. compute hashes
4. load neuron annotations
5. define retained neuronal population
6. construct `body_id -> node_index`
7. stream/read connectivity
8. remove edges whose endpoints are not retained neurons
9. apply `minimum_synapse_count`
10. determine presynaptic sign/weight
11. sort by source node
12. build CSR arrays
13. save arrays
14. save compact metadata
15. save a manifest
16. release all raw DataFrames and exit

The manifest should contain at least:

```json
{
  "dataset": "MaleCNS v1.0",
  "minimum_synapse_count": 5,
  "neuron_count": 0,
  "edge_count": 0,
  "raw_file_hashes": {},
  "processed_file_hashes": {},
  "dtype": {
    "destination": "uint32",
    "weight": "float32"
  }
}
```

Fill real counts at runtime.

---

# 9. Preprocessing memory safety

Because the machine has 8 GB RAM:

- prefer Arrow/Polars/chunked operations over materializing unnecessary duplicate pandas tables
- cast columns down early
- delete intermediate tables explicitly
- run garbage collection between large phases if necessary
- save intermediate compact arrays to disk
- avoid keeping raw connectivity and sorted copies simultaneously if preventable
- consider external/chunked sorting if the raw operation becomes memory-heavy

The preprocessing phase may temporarily use more RAM than simulation.

That is acceptable as long as it remains stable and is a one-time operation.

If preprocessing approaches memory pressure, chunk it.

Do not solve preprocessing problems by increasing runtime complexity.

---

# 10. Edge-sign / transmitter approximation

Keep this simple.

If using neurotransmitter predictions to assign sign, use a documented fixed approximation.

For example:

```text
ACh        +1
GABA       -1
Histamine  -1
Glutamate  chosen documented baseline sign
unknown    chosen documented fallback
```

Do not claim this reproduces receptor-level physiology.

The implementation should make the sign policy configurable:

```yaml
transmitter_signs:
  acetylcholine: 1.0
  gaba: -1.0
  histamine: -1.0
  glutamate: -1.0
  unknown: 1.0
```

The exact chosen defaults should follow the baseline simulator being reused, if one is reused.

Do not tune transmitter signs to make Pong performance better.

## 10.1 Weight magnitude policy (added in Revision 2)

Edge signs are defined above; edge magnitudes are an equally load-bearing choice and need the same discipline.

Decide once, before Stage 3, between:

```text
raw synapse_count
log1p(synapse_count)
in/out-degree-normalized synapse_count
```

Rationale: raw counts let hub neurons with thousands of output synapses dominate the dynamics. The chosen weight policy plus the visual input-drive form (injected current vs. conductance vs. Poisson rate) largely determines whether drive dies out, produces useful asymmetry, or ignites runaway global activity.

- Freeze the policy in `config/brain.yaml` before any closed-loop run.
- Record it in the graph manifest and run provenance.
- Never tune it against Pong outcomes; at most tune against the fixed calibration batteries (§19, §22).
- Expect most Stage 3–6 debugging to live here.

---

# 11. Reuse before reinvention

Prior art has already been identified (added in Revision 2). Adapt it; do not reinvent it.

| Repository | License | Dataset | What to take |
|---|---|---|---|
| `jaredpalmer/fly-dating-app` (WING) | MIT | MaleCNS v1.0 | MaleCNS data loading; retinotopic pixel→photoreceptor mapping (3,335 R1–R6 + 811 R8 wired) — the basis for §17 Option A |
| `philshiu/Drosophila_brain_model` | MIT | FlyWire v630/v783 | Published, tested Brian2 LIF kernel and graph handling — primary kernel design reference |
| `eonsystemspbc/fly-brain` | GPL-2.0+ | FlyWire v783 | Whole-brain LIF with multi-simulator benchmarks — design reference only; no code copying unless this project becomes GPL |
| `snedea/flybrain` | MIT | FlyWire v783 | Event-driven LIF kernel running 139k neurons in real time — proof of the §51.4 architecture |
| `nftechie/flm` | MIT | MaleCNS v1.0 | A second MaleCNS loading path; a published negative result worth reading |

Rules:

- License rule: MIT repositories may be copied with attribution in `THIRD_PARTY.md`. The GPL repository is read-for-design only.
- No forks. Clone reference repositories to a scratch directory outside this repository.
- The kernel is dataset-agnostic: borrow kernel design from the FlyWire projects and feed it MaleCNS data via the WING-style loader.
- Still do not copy:

```text
game-specific controller
reinforcement learning
plasticity
reward
training
game-specific action mapping
```

- Preserve license notices and attribution.
- The new contribution should be the Fly Pong closed loop, not a from-scratch rewrite of a whole-connectome engine unless that rewrite is genuinely required.

---

# 12. Neural dynamics

Use one fixed neural model across both flies.

A simple leaky integrate-and-fire or similarly lightweight fixed dynamical model is sufficient.

Requirements:

```text
fixed graph
fixed weights
fixed neural parameters
no online learning
no reward
no weight updates
```

Possible state arrays:

```text
v[N]                 float32
syn_current[N]       float32
refractory[N]        compact integer/float
spiked[N]            bool/uint8
rate_trace[N]        optional only where required
```

Do not maintain a long firing-rate trace for every neuron if it is not needed.

For output decoding, maintain traces only for the selected output populations.

For telemetry, sample a small fixed set of neurons.

---

# 13. Do not require real-time neural simulation

This is a firm design decision.

There are two clocks:

```text
simulation time
wall-clock time
```

They do not have to match.

Example:

```text
20 seconds of Pong simulation
takes
80 seconds to compute
```

That is fine.

Output:

```text
ticks.npz
summary.json
```

Then render:

```text
20-second smooth video at 50/60 fps
```

from the recorded trajectory.

The public video is a replay of the genuine simulation.

Do not describe an offline run as “real-time” if it was not.

---

# 14. Master simulation timestep

Start with an outer control/game timestep around:

```text
OUTER_DT = 20 ms
GAME_HZ  = 50
```

If the neural kernel uses a smaller internal timestep, advance it enough internal steps to cover 20 ms.

At every outer tick:

```text
1. Build each player's visual observation from current Pong state.
2. Convert observation into visual-neuron drive.
3. Advance each neural state through 20 ms simulated time.
4. Update fixed output rate traces.
5. Decode one signed action per player.
6. Advance Pong physics by 20 ms.
7. Record compact telemetry.
```

Do not tie this loop to actual display refresh rate.

---

# 15. The visual problem should be simplified aggressively

Do not show the fly the normal spectator Pong screen.

Each fly gets an egocentric visual field centered on its own paddle.

This removes unnecessary inference.

The fly does not need to determine:

- which paddle belongs to it
- absolute screen coordinates
- score
- court boundaries
- opponent identity
- text
- HUD elements

Initially, show it only the ball.

Conceptually:

```text
black visual field
+
bright moving target
```

This converts Pong into a visual steering problem.

---

# 16. Egocentric observation

For Fly A:

```text
error_A = ball_y - paddle_A_y
```

For Fly B:

```text
error_B = -(ball_y - paddle_B_y)
```

The sign inversion makes Fly B face the opposite direction while allowing both players to use the same neural decoder.

Normalize error:

```text
e = clip(error / VIEW_SPAN, -1, 1)
```

Map to a visual coordinate.

For a simple 1D representation:

```text
-1  = one side of visual field
 0  = center
+1  = opposite side
```

For a small image representation:

```text
width  = 128
height = 64
background = black
ball = bright Gaussian/circle
```

The exact dimensions are not important.

Small is preferable.

---

# 17. The visual encoder

Prefer a simple, reproducible visual input pathway.

Two acceptable versions:

## Option A — adapt WING's MaleCNS photoreceptor mapping (preferred)

`jaredpalmer/fly-dating-app` already maps image positions onto MaleCNS v1.0 photoreceptors (3,335 R1–R6 + 811 R8 wired). Adapt that mapping, verify it against the annotations, and freeze it. (Added in Revision 2.)

`TuragaLab/flyvis` (Lappalainen et al., Nature 2024) remains a conceptual reference for retinotopic mapping, but it is FlyWire-based, PyTorch/GPU-oriented, and built on trained networks — take the idea, not the code.

## Option B — construct the smallest defensible mapping

If no usable mapping is available, define a fixed set of visual input neurons/columns with spatial ordering derived from available annotations/connectivity.

Then map the bright target onto those inputs.

The mapping must be frozen before Pong evaluation.

Do not learn the retinal mapping from Pong score.

---

# 18. Visual stimulus filtering

The fly should not necessarily receive instantaneous binary pixels.

A small visual low-pass is acceptable:

```text
filtered_input =
    alpha * previous_input
  + (1 - alpha) * current_input
```

Use the same filter for both players.

Keep all visual parameters in:

```text
config/vision.yaml
```

Example:

```yaml
image_width: 128
image_height: 64
target_sigma_px: 3.0
input_lowpass_ms: 30
view_span: 0.75
```

Do not tune these against match wins.

Tune only enough to generate stable measurable visual responses.

---

# 19. Visual calibration before Pong

Before building a closed-loop game, create:

```text
scripts/calibrate_vision.py
```

Run a fixed stimulus battery:

```text
A. black field
B. centered target, held ≥ 2 s
C. target far to side 1, held ≥ 2 s
D. target far to side 2, held ≥ 2 s
E. target sweep side 1 → side 2
F. target sweep side 2 → side 1
G. held target with a sudden direction reversal mid-recording
H. onset/offset control (target appears and disappears without drifting)
```

Record:

```text
visual input activity
selected optic-lobe sample
candidate descending-neuron activity
overall spike count
```

The purpose is not to prove biological realism.

The purpose is to answer:

> Does target location produce reproducible downstream differences?

Fly optic-lobe circuits are strongly motion/transient-biased (added in Revision 2): a drifting dot will reliably produce onset responses, but the steering readout needs sustained, position-tuned lateral responses, because the ball sits at roughly constant error for long stretches. Treat "transient-only responses" as a distinct failure mode with its own diagnosis (stronger input low-pass, drive shaping); trials B–D and G–H exist to separate the two.

Do not proceed to closed-loop Pong until there is at least some measurable sustained directional signal downstream.

---

# 20. Motor readout philosophy

The motor decoder must be:

```text
fixed
simple
identical for both flies
transparent
independent of Pong coordinates
```

Ideal form:

```text
right_population_activity - left_population_activity
```

produces:

```text
signed steering value
```

Then:

```text
steering value
    ↓
paddle velocity
```

No game-aware logic.

---

# 21. Candidate descending readout

Start with biologically plausible bilateral steering-related descending neurons if available in the MaleCNS annotations.

DNa02 is a reasonable first candidate for a left/right steering-style readout.

However:

**Do not make the whole project depend on DNa02 firing correctly under the approximate neural model.**

The neural dynamics are a model, not a perfect living fly.

If DNa02 is silent or useless, perform a fixed calibration screen over bilateral descending-neuron candidates.

---

# 22. Decoder calibration without training

This is not reinforcement learning.

Do not run Pong.

Instead, present:

```text
left visual target
center visual target
right visual target
```

to the neural model.

For each bilateral descending candidate:

```text
measure response to left
measure response to center
measure response to right
```

Prefer a candidate whose signed bilateral response changes consistently with target side.

Example score:

```text
signed_activity = rate_right - rate_left

lateralization_score =
    mean(signed_activity | right target)
  - mean(signed_activity | left target)
```

Also penalize:

```text
large center bias
extremely low activity
inconsistent response
missing bilateral counterpart
```

Once a decoder population is selected:

```text
freeze it
save IDs
save bias
save scale
save smoothing
```

Do not reselect it based on Pong score.

---

# 23. Rate smoothing

Do not map individual spikes directly to instantaneous paddle movement.

Maintain a short exponentially decaying rate estimate for only the output neurons.

For side `s`:

```text
rate_s(t) =
    decay * rate_s(t-1)
  + new_spike_contribution
```

Start with a smoothing timescale around:

```text
100–200 ms
```

Then:

```text
signed = rate_right - rate_left
```

Estimate a center bias from centered-target calibration:

```text
corrected = signed - center_bias
```

Normalize by a calibration scale:

```text
normalized = corrected / response_scale
```

Squash:

```text
action = tanh(normalized)
```

So:

```text
action ∈ [-1, +1]
```

Then:

```text
paddle_velocity = VMAX * action
```

---

# 24. Anti-cheating API boundary

Make it structurally difficult to sneak Pong information into the decoder.

Correct:

```python
class SteeringDecoder:
    def update(self, spike_counts, dt):
        ...
        return action
```

Wrong:

```python
class SteeringDecoder:
    def update(self, spike_counts, ball_y, paddle_y, ball_vy):
        ...
```

Similarly:

```text
BrainState
```

must know nothing about:

```text
Pong
score
ball coordinates
winning
paddle geometry
```

And:

```text
PongEnv
```

must know nothing about:

```text
DNa02
spikes
connectome
photoreceptors
```

It accepts only:

```text
left_action  ∈ [-1, 1]
right_action ∈ [-1, 1]
```

This separation is a credibility feature.

---

# 25. Important intermediate milestone before Pong

Before implementing full Pong, build a tiny diagnostic window:

```text
VISUAL TARGET
      ↓
FLY VISUAL INPUT
      ↓
CONNECTOME
      ↓
LEFT / RIGHT OUTPUT RATES
      ↓
ONE RECTANGLE MOVES
```

Manual test:

```text
put target above
put target center
put target below
```

Observe whether the neural output changes and whether the rectangle moves correspondingly.

This is the single most important milestone.

If this does not work, Pong will not fix it.

---

# 26. Pong environment

Write a minimal custom Pong environment.

Do not bring in a full game engine.

Pygame is sufficient for local display, but the physics itself should be independent of Pygame.

Use normalized coordinates.

Example:

```text
court x:       -1.0 ... +1.0
court y:       -0.75 ... +0.75

left paddle x:  -0.92
right paddle x: +0.92

paddle height:  0.28
paddle width:   0.03

ball radius:    0.025
```

The exact values can be adjusted for playability.

---

# 27. Ball speed

Do not make Pong arcade-fast initially.

The connectome model needs time to react.

Start with a horizontal speed that makes one court traversal take on the order of seconds.

For example, roughly:

```text
0.7–0.8 normalized x units/second
```

plus moderate vertical velocity.

Initial vertical velocity:

```text
random in a bounded range
```

Avoid a perfectly horizontal serve.

Do not continuously speed up the ball after every hit in V0/V1.

Keep the environment stationary.

---

# 28. Collision physics

Top/bottom walls:

```text
invert vertical velocity
```

Paddle impact:

```text
invert horizontal velocity
```

Add a small deterministic dependence on impact location:

```text
impact =
    (ball_y - paddle_y)
    / (paddle_height / 2)
```

Then:

```text
ball_vy += impact_gain * impact
```

This reduces endless identical rallies.

Clamp speeds if required.

Do not inject large random bounce noise unless necessary.

Prefer deterministic physics for replayability.

---

# 29. V0 environment

V0 has:

```text
left side  = fly-controlled paddle
right side = reflecting wall
```

The right wall simply returns the ball.

Flow:

```text
fly paddle
    ↓
ball crosses court
    ↓
right wall reflects it
    ↓
ball returns
    ↓
fly attempts interception
```

If the fly misses:

```text
record miss
reset serve
continue
```

Do not implement an AI opponent in V0.

---

# 30. V0 loop

Pseudo-code:

```python
graph = ConnectomeGraph.load(...)
brain = BrainState(graph, seed=BRAIN_SEED)
decoder = SteeringDecoder.load(...)
env = PongV0(...)

while simulated_time < duration:
    observation = render_egocentric_view(
        ball=env.ball,
        paddle=env.left_paddle,
        facing="right",
    )

    visual_drive = retina.encode(observation)

    spikes = brain.advance(
        duration_ms=20,
        external_drive=visual_drive,
    )

    action = decoder.update(
        spikes=spikes,
        dt=0.020,
    )

    env.step(
        left_action=action,
        dt=0.020,
    )

    recorder.append(...)
```

Do not render every step during early performance testing unless useful.

---

# 31. V0 metrics

Record:

```text
simulated time
ball x/y
ball vx/vy
paddle y
action
left output rate
right output rate
visual target coordinate
hit count
miss count
serve count
```

Optional sampled neural telemetry:

```text
a few visual neurons
a few optic-lobe neurons
selected descending neurons
```

Do not save every spike from 165k neurons forever.

That can create enormous files.

---

# 32. V0 acceptance criteria

V0 is complete when all of the following hold.

## 32.1 Visual integrity

Changing target position changes visual input drive.

## 32.2 Neural propagation

Visual stimulation changes activity downstream.

## 32.3 Directional signal

A fixed bilateral output produces measurable variation with target side.

## 32.4 Action

That neural output controls paddle velocity.

## 32.5 Closed loop

Paddle movement changes subsequent target error.

## 32.6 No hidden controller

The motor decoder does not directly read:

```text
ball_y
ball_vy
paddle_y
target_y
future trajectory
```

## 32.7 Reproducibility

Same:

```text
graph
config
seed
serve sequence
```

produces the same recorded run to expected numerical precision.

## 32.8 Behavior

The paddle is not permanently pinned to one boundary for every condition.

It does not need to be good.

Occasional successful interception is enough.

---

# 33. V0 black-screen sanity test

Run the same V0 configuration twice:

### Run A

Normal ball visual input.

### Run B

Black visual field while keeping all other game states equivalent.

If paddle behavior is essentially identical across both conditions, the game may not actually be driven by the visual pathway.

Diagnose that before V1.

This is a sanity check, not a formal causal experiment.

---

# 34. V1 architecture

V1 should reuse V0 almost unchanged.

Shared:

```python
graph = ConnectomeGraph.load(...)
```

Separate states:

```python
brain_a = BrainState(graph, seed=SEED_A)
brain_b = BrainState(graph, seed=SEED_B)
```

Both reference the same graph arrays.

They must not mutate graph arrays.

State A and State B must not share mutable neural arrays.

---

# 35. V1 visual symmetry

Fly A:

```text
error_A = ball_y - paddle_A_y
```

Fly B faces the opposite direction:

```text
error_B = -(ball_y - paddle_B_y)
```

Then feed each error through the same observation/retinal pipeline.

The mirroring belongs in the observation transform.

Do not write a different decoder for Fly B.

The desired symmetry is:

```text
same brain model
same visual mapping
same decoder
different view
different state
```

---

# 36. V1 loop

Pseudo-code:

```python
graph = ConnectomeGraph.load(...)

brain_a = BrainState(graph, seed=SEED_A)
brain_b = BrainState(graph, seed=SEED_B)

decoder_a = SteeringDecoder.from_config(...)
decoder_b = SteeringDecoder.from_config(...)

env = PongV1(...)

while not env.done:

    # Visual observations
    obs_a = render_egocentric_view(
        ball=env.ball,
        paddle=env.left_paddle,
        mirrored=False,
    )

    obs_b = render_egocentric_view(
        ball=env.ball,
        paddle=env.right_paddle,
        mirrored=True,
    )

    # Retinal input
    drive_a = retina.encode(obs_a)
    drive_b = retina.encode(obs_b)

    # Neural dynamics
    spikes_a = brain_a.advance(
        duration_ms=20,
        external_drive=drive_a,
    )

    spikes_b = brain_b.advance(
        duration_ms=20,
        external_drive=drive_b,
    )

    # Fixed motor readout
    action_a = decoder_a.update(spikes_a, dt=0.020)
    action_b = decoder_b.update(spikes_b, dt=0.020)

    # Pong
    env.step(
        left_action=action_a,
        right_action=action_b,
        dt=0.020,
    )

    # Compact telemetry
    recorder.append(
        env=env,
        action_a=action_a,
        action_b=action_b,
        decoder_a=decoder_a,
        decoder_b=decoder_b,
    )
```

---

# 37. V1 brain reset policy

At the start of a completely new match:

```text
reset Brain A
reset Brain B
reset decoder traces
reset game
```

After an individual point:

```text
do not reset the brains
```

Instead:

```text
brief simulated pause
reset/serve ball
continue
```

Let neural state decay naturally through the point transition.

This avoids teleporting the brain to its initial state after every score.

If persistent state causes pathological behavior, document and investigate before changing policy.

---

# 38. Avoid artificial personalities

Do not create differences like:

```text
Fly A trained on horror movies
Fly B trained on bars
```

for V1.

Use identical neural parameters.

Natural asymmetry comes from:

```text
different visual history
serve angle
ball trajectory
possibly independent noise seeds
```

If the neural model is deterministic, that is acceptable.

The game itself will usually break symmetry.

---

# 39. Randomness policy

Prefer deterministic randomness with explicit seeds.

One match should have:

```text
game_seed
brain_a_seed
brain_b_seed
```

Example:

```text
game_seed    = 42
brain_a_seed = 1042
brain_b_seed = 2042
```

If the neural model has no stochastic term, brain seeds may not matter.

Do not introduce neural noise merely to make matches dramatic.

Only use it if it belongs to the chosen neural baseline.

---

# 40. Scoring

Keep scoring classic.

Recommended first version:

```text
first to 5
```

After a point:

```text
short pause
serve again
```

Choose a deterministic serve policy, such as:

```text
alternate serve direction
```

or:

```text
serve toward the player that conceded
```

Pick one and freeze it.

Do not tune serve logic to manufacture close games.

---

# 41. Frontend: where the user sees the flies play

For V0/V1, the frontend is a **local desktop game/replay window**, not a website.

Use Pygame or another tiny 2D renderer.

Run something like:

```bash
python scripts/run_v1.py --record
```

There are two acceptable display modes.

## Mode A — live preview

If simulation is fast enough, display the match while it computes.

## Mode B — offline replay

If simulation is slow:

```text
simulate without expensive rendering
    ↓
save run log
    ↓
open the replay window afterward
```

Mode B is the recommended default for the 8 GB M2.

---

# 42. Spectator layout

Keep the main screen unmistakably Pong.

Example:

```text
┌─────────────────────────────────────────────────────┐
│ FLY A                  2 — 3                  FLY B │
│                                                     │
│   █                         ●                    █   │
│   █                                              █   │
│   █                                              █   │
│                                                     │
│ A eye:  ----●----             ----●----  :B eye    │
│ A L/R:  8.2 / 14.1 Hz       11.0 / 6.4 Hz :B      │
│ A cmd:  +0.31                  -0.27      :B        │
└─────────────────────────────────────────────────────┘
```

Show:

- Pong court
- paddles
- ball
- score
- Fly A / Fly B labels
- small eye-view indicator
- left/right readout values
- current signed command

Optional:

- small neural raster sample

Do not show a giant 165k-node graph during gameplay.

It will be unreadable and expensive.

---

# 43. Eye-view panel

This is worth implementing.

For each fly, show the exact simplified visual stimulus being injected.

Example:

```text
FLY A VIEW
────────●───────

FLY B VIEW
────●───────────
```

This makes the causal chain legible:

```text
ball appears on one side
    ↓
neural readout changes
    ↓
paddle moves
```

It also reassures viewers that the fly is not simply receiving the ball coordinate.

---

# 44. Neural telemetry panel

Do not stream all 165k neurons.

For each fly show:

```text
left decoder rate
right decoder rate
signed decoder output
paddle command
```

Optionally show a tiny raster from perhaps:

```text
16–32 visual neurons
16–32 intermediate neurons
selected output neurons
```

This is enough to visually communicate activity.

---

# 45. Separation of simulation and rendering

This is mandatory.

The simulator should produce a run log.

The renderer should consume the run log.

Do not make physics/neural state dependent on display frame timing.

Pipeline:

```text
SIMULATION
    ↓
ticks / events / summary
    ↓
REPLAY
    ↓
Pygame replay view
```

Benefits:

- lower runtime memory/CPU pressure
- deterministic reproduction
- easy styling changes
- smooth video even when simulation is slow
- no need to rerun expensive brain simulation to change fonts/layout

---

# 46. Run-directory format

Every run should create:

```text
runs/
└── YYYYMMDD_HHMMSS_match_name/
    ├── config.json
    ├── provenance.json
    ├── summary.json
    ├── ticks.npz
└── sampled_activity.npz   # optional
```

`config.json` should include:

```text
graph threshold
graph manifest/hash
neural parameters
visual parameters
decoder neuron IDs
decoder bias/scale
decoder smoothing
Pong parameters
all seeds
target score
```

`provenance.json` should include:

```text
MaleCNS version
source file hashes
processed graph hashes
code git commit if available
runtime package versions
machine info
```

---

# 47. Compact tick logging

At each outer tick save only what is needed for replay/analysis:

```text
time
ball_x
ball_y
ball_vx
ball_vy
paddle_a_y
paddle_b_y
action_a
action_b
left_rate_a
right_rate_a
left_rate_b
right_rate_b
score_a
score_b
visual_target_a
visual_target_b
```

Do not save all neuron voltages at every tick.

That would be wasteful.

Sampled neural activity can be separately bounded.

---

# 48. Deterministic replay test

Given the same:

```text
processed graph
config
brain seeds
game seed
```

the simulation should produce the same:

```text
actions
ball trajectory
scores
```

to expected numerical precision.

The replay renderer must not influence the simulation.

This test is especially important if another AI is iteratively modifying the project.

---

# 49. M2/8 GB memory budget philosophy

Exact memory depends on implementation, but the goal should be:

```text
processed graph          hundreds of MB, not multiple GB
BrainState A             modest
BrainState B             modest
Python/runtime           bounded
telemetry                bounded
macOS                    leaves sufficient headroom
```

The implementation must print memory-relevant stats at startup:

```text
neurons
edges
graph array sizes
brain-state array sizes
estimated total numeric-array footprint
```

If available, also print process resident memory after graph load and after both brains initialize.

Do not guess silently.

Measure.

---

# 50. Performance benchmark script

Create:

```text
scripts/benchmark_graph.py
```

It should:

1. load processed graph
2. initialize one brain
3. simulate a short fixed stimulus
4. report simulated milliseconds per wall-clock second
5. initialize a second brain
6. repeat
7. report RAM usage if available

Example output:

```text
Graph:
  neurons: 165,xxx
  edges:   4,xxx,xxx

One brain:
  1.00 simulated sec = 1.8 wall sec

Two brains:
  1.00 simulated sec = 3.5 wall sec

RSS after graph: ...
RSS after 2 states: ...
```

The result determines whether V1 can be previewed live or should always run offline.

---

# 51. Performance optimization order

If the project is slow, optimize in this order.

## 51.1 First

Turn off expensive live rendering during simulation.

## 51.2 Second

Ensure graph is shared between brains.

## 51.3 Third

Use compact dtypes.

## 51.4 Fourth — event-driven propagation is the default (added in Revision 2)

Avoid Python loops over edges, and go further than a full-graph sparse matvec per substep: process only the outgoing edges of neurons that actually spiked. With realistic sparse firing this is one to two orders of magnitude cheaper, and likely makes the native-extension step (51.7) unnecessary on the M2.

`snedea/flybrain` demonstrates the architecture — 139k neurons stepping in real time inside a browser worker. Port the approach to NumPy, not the code.

## 51.5 Fifth

Memory-map large immutable arrays if beneficial.

## 51.6 Sixth

Profile actual hotspots.

## 51.7 Seventh

Use a native extension/Numba/Cython/C++ kernel if required.

## 51.8 Eighth

Increase edge threshold.

Do not prematurely reduce neuron count before confirming edge processing is the real bottleneck.

---

# 52. Failure ladder

Use this sequence rather than random tweaking.

## Failure A — preprocessing runs out of memory

Actions:

```text
use chunked reads
drop unused columns immediately
cast dtypes earlier
avoid duplicated DataFrames
save intermediate arrays
use streaming/external sort
```

Do not change the scientific model yet.

## Failure B — simulator graph does not fit comfortably

Actions:

```text
confirm only processed arrays are loaded
confirm graph exists once
remove unnecessary per-edge arrays
increase minimum synapse threshold
memory-map immutable arrays
```

## Failure C — nothing fires

Check:

```text
visual inputs receive drive
visual input neuron IDs are correct
neural timestep is correct
threshold/reset logic
edge weights
sign policy
```

Do not touch Pong physics.

## Failure D — visual neurons respond but downstream activity does not

Check:

```text
graph connectivity from visual inputs
edge-pruning threshold
weight scaling
signs
baseline tonic input assumptions of reused simulator
```

If pruning disconnected the useful path:

```text
lower threshold from >=5 to >=4
then >=3 if necessary
```

## Failure E — candidate DNa02 output is silent

Do not artificially inject DNa02.

Run the descending-output calibration and select another bilateral visually responsive candidate.

Freeze it afterward.

## Failure F — paddle always moves one direction

Check:

```text
left/right identity
center bias
mirroring logic
asymmetric cell count
decoder baseline
```

Use center-stimulus bias subtraction.

## Failure G — paddle oscillates rapidly

Increase readout smoothing:

```text
100 ms
→ 150 ms
→ 200 ms
```

or reduce maximum paddle speed.

Do not add a PID controller that reads ball error directly.

## Failure H — paddle responds but cannot reach the ball

Modify game difficulty:

```text
slower ball
taller paddle
higher paddle max speed
```

Do not retrain the brain.

## Failure I — paddle intercepts everything too easily

Modify game difficulty:

```text
smaller paddle
faster ball
larger bounce-angle effect
```

Do not deliberately damage neural behavior.

## Failure J — two brains are too slow

Do:

```text
offline simulation
no live neural raster
shared graph
native/vectorized stepping
higher edge threshold
```

Only then consider the subgraph fallback.

---

# 53. Subgraph fallback for the 8 GB Mac

If even a 3–6M-edge whole-neuron graph is unusable, do not abandon the project.

Construct a connectivity-relevant subgraph between:

```text
visual input populations
        ↓
downstream network
        ↓
candidate descending output populations
```

Possible strategy:

1. start from visual input nodes
2. compute forward reachability to a bounded depth or until output region
3. compute reverse reachability from selected descending outputs
4. keep the intersection plus necessary intermediate nodes
5. preserve strong connections among retained nodes
6. save a separate manifest

If using this fallback, change public wording.

Do not say:

> two full 165k-neuron brains play Pong

Say:

> two simulations of a MaleCNS visual-to-descending network play Pong

or:

> Pong driven by a visual-to-motor subnetwork extracted from the MaleCNS connectome

Honesty is more important than the number in the headline.

---

# 54. Do not optimize Pong score

This is a central project rule.

The objective is not:

```text
maximize win rate
```

The objective is:

```text
make the closed neural loop genuine
```

If the flies are terrible:

```text
Fly A 3
Fly B 2
many misses
```

that is acceptable.

Potentially it is more interesting than suspiciously perfect play.

Do not secretly introduce:

```python
if ball_y > paddle_y:
    move_up()
```

or any equivalent.

---

# 55. Parameters that may be adjusted

These are legitimate engineering/game parameters:

```text
ball speed
paddle height
paddle maximum speed
visual target size
visual field span
visual low-pass time
decoder smoothing time
decoder center bias
decoder normalization scale
edge threshold
```

But use clear rules.

### Calibration parameters

Choose from fixed visual calibration data, not match outcomes:

```text
center bias
response scale
decoder candidate
```

### Game parameters

Choose for a playable timescale:

```text
ball speed
paddle size
paddle VMAX
```

Do not run hundreds of matches and optimize these for score.

---

# 56. Tests

Implement tests before polishing visuals.

## 56.1 Preprocess test

Verify:

```text
no invalid body IDs
no NaN weights
all destination indices < N
row_ptr monotonic
row_ptr[-1] == E
```

## 56.2 Dtype test

Ensure body IDs never become float.

## 56.3 Graph immutability test

Brain A and Brain B cannot mutate graph arrays.

## 56.4 State-independence test

Changing Brain A dynamic state does not alter Brain B.

## 56.5 Vision test

Moving target position changes visual input pattern.

## 56.6 Mirror test

Fly B's mirrored observation has the expected sign reversal.

## 56.7 Neural smoke test

A strong controlled visual stimulus produces downstream activity.

## 56.8 Decoder test

Synthetic increased right-output firing produces one action sign.

Synthetic increased left-output firing produces the opposite sign.

## 56.9 Decoder API leakage test

Decoder signature contains no Pong state.

## 56.10 Pong physics test

Check wall, paddle, score, serve, clamping behavior.

## 56.11 Determinism test

Identical seeds/config produce identical tick logs.

## 56.12 Replay test

Replay coordinates exactly match saved simulation coordinates.

---

# 57. Recommended implementation order

Do not build all pieces simultaneously.

Follow this order.

## Stage 1 — repository and configuration

Create:

```text
package
config files
logging
tests
```

No UI work beyond a placeholder.

### Done when

```text
pytest runs
configs load
project installs locally
```

---

## Stage 2 — download and preprocess MaleCNS data

Implement:

```text
download/verification
edge filtering
ID mapping
CSR generation
manifest
```

Start with:

```text
minimum_synapse_count = 5
```

### Done when

The compact graph loads without raw files and prints measured memory statistics.

---

## Stage 3 — one neural state

Implement/load fixed neural kernel.

Run a synthetic current injection into a small selected input population.

### Done when

The network advances deterministically without exploding or producing NaNs.

---

## Stage 4 — visual input

Implement egocentric target rendering and retinal mapping.

Run fixed target positions.

### Done when

Different target positions generate different input patterns.

---

## Stage 5 — downstream visual response

Run target sweep through the graph.

### Done when

Visual stimulation measurably changes downstream activity.

If not, diagnose graph threshold/model assumptions.

Do not add Pong.

---

## Stage 6 — decoder calibration

Test DNa02 or another biologically plausible bilateral steering candidate.

If unusable, screen bilateral descending candidates using fixed visual stimuli.

Freeze:

```text
decoder neuron IDs
center bias
scale
smoothing
```

### Done when

Target side produces a reproducible signed decoder difference.

---

## Stage 7 — rectangle test

Create a minimal local window.

No Pong ball physics yet.

Move a visual target manually or on a scripted trajectory.

Use the neural decoder to move one rectangle vertically.

### Done when

The rectangle's motion visibly depends on target position through the neural network.

This is the most important milestone.

---

## Stage 8 — V0 Pong

Add:

```text
ball
walls
fly paddle
reflecting opposite wall
miss/reset
```

### Done when

The one fly participates in a genuine closed-loop interception task.

---

## Stage 9 — recorder

Save every compact outer tick.

### Done when

A V0 run can be reproduced from saved state and summary.

---

## Stage 10 — replay renderer

Create Pygame/local replay.

### Done when

A slow simulation can be viewed later as a smooth match.

---

## Stage 11 — second brain state

Instantiate:

```text
BrainState A
BrainState B
```

against one shared graph.

### Done when

Memory use remains acceptable and states are independent.

---

## Stage 12 — V1

Replace reflecting wall with second neural paddle.

Mirror Fly B's observation.

### Done when

Both paddles are controlled only by their own neural outputs and points are scored.

---

## Stage 13 — spectator overlay

Add:

```text
score
eye view
left/right output rates
signed command
small neural activity strip
```

### Done when

A viewer can understand the closed loop without reading code.

---

## Stage 14 — final verification and handoff (revised in Revision 2.1: no launch video)

Run several seeds only to confirm a legible, representative example exists.

Important:

Do not modify neural parameters based on which seed wins.

Selecting a representative/entertaining deterministic run for presentation is okay.

Keep the run seed public.

No launch video is produced. The deliverable is the working project plus its local replay window.

### Done when

- All Stage 1–13 done-when conditions hold.
- The full checklist in §68 passes.
- A completed match can be replayed in the local replay window from one command.
- The working tree is left uncommitted for the owner, who commits and pushes once at project completion.

---

# 58. V1 acceptance criteria

V1 is finished when:

1. one immutable processed MaleCNS graph is loaded
2. two independent dynamic brain states reference it
3. both receive only their own egocentric visual stimulus
4. both use the same visual encoder
5. both use the same neural parameters
6. both use the same decoder configuration
7. both control separate paddles
8. there is no backup Pong AI
9. points can actually be scored
10. runs are deterministic under fixed seeds/config
11. recorded replay matches simulated trajectory
12. visual blackout materially changes visual drive
13. a complete match can be replayed locally
14. the entire workflow runs on the M2/8 GB machine without cloud compute

Once these are true:

**stop V1.**

Do not add features before producing the first public clip.

---

# 59. Local commands the finished project should aim for

One-time data preparation:

```bash
python scripts/prepare_data.py \
  --min-synapses 5
```

Benchmark:

```bash
python scripts/benchmark_graph.py
```

Visual calibration:

```bash
python scripts/calibrate_vision.py
```

Decoder calibration:

```bash
python scripts/calibrate_decoder.py
```

V0:

```bash
python scripts/run_v0.py \
  --game-seed 42 \
  --brain-seed 1001 \
  --record
```

V1:

```bash
python scripts/run_v1.py \
  --game-seed 42 \
  --brain-a-seed 1001 \
  --brain-b-seed 2001 \
  --target-score 5 \
  --record
```

Replay:

```bash
python scripts/render_run.py runs/<run_id>
```

Nothing in this workflow should require:

```text
AWS
GCP
RunPod
remote GPU
remote API
backend service
database
web server
```

---

# 60. Suggested startup output

When V1 starts, print something like:

```text
Fly Pong

Dataset
-------
MaleCNS: v1.0
Neurons retained: 165,xxx
Edges retained:   4,xxx,xxx
Min synapses:     5

Memory
------
Graph arrays:     xxx MB
Brain A state:    xx MB
Brain B state:    xx MB
Process RSS:      xxx MB

Decoder
-------
Type/population:  ...
Left IDs:         ...
Right IDs:        ...
Smoothing:        150 ms
Center bias:      ...
Scale:            ...

Seeds
-----
Game:             42
Brain A:          1001
Brain B:          2001

Mode
----
Offline simulation + replay
```

This is useful both for debugging and for credibility.

---

# 61. README language

Use wording along these lines:

> Fly Pong runs two independent dynamic simulations over a shared MaleCNS-derived anatomical connectivity graph. Each player receives a simplified egocentric visual representation of the Pong ball. Modeled neural activity propagates through fixed connectome weights, and a fixed bilateral descending-neuron readout is converted into paddle velocity. There is no reinforcement learning, no Pong training, no reward signal, and no direct game-state controller.

Then add:

> The anatomical connectivity is reconstructed biological data. The neural dynamics, visual encoding, pruning threshold, and game-control readout are engineered modeling choices. This project should not be interpreted as a validated simulation of a living fruit fly understanding or playing Pong.

If using the subgraph fallback, say so explicitly.

If using edge pruning, state the threshold explicitly.

---

# 62. Public wording

Good:

> Two simulations of the fly MaleCNS connectome are playing Pong against each other. Neither was trained on Pong.

Good:

> I connected the new fly connectome to Pong twice and let the two simulations play each other.

Good:

> Same connectome. Two independent neural states. One Pong ball. No training.

Avoid:

> Two real fly brains are playing Pong.

Avoid:

> I uploaded two flies into Pong.

Avoid:

> The flies understand Pong.

Avoid claiming the full ~165k graph if the final implementation uses a much smaller extracted subnetwork.

---

# 63. What should appear in the replay view (revised in Revision 2.1)

The replay view should prioritize legibility over scientific detail.

Show:

```text
Fly A                     Fly B
score                      score

paddle       ball       paddle

small eye view           small eye view
L/R activity             L/R activity
command                   command
```

Optional caption:

```text
MaleCNS connectome
fixed neural dynamics
no training
```

Do not make the replay primarily a giant neural visualization.

Pong is the visual hook.

The neural indicators are the evidence layer.

---

# 64. What success looks like

A successful V1 does not require brilliant Pong.

A perfectly acceptable result is:

```text
many misses
short rallies
slow reactions
occasional strange motion
final score 5–3
```

The result should look like a nervous system struggling with an artificial task.

That can be more interesting than perfect tracking.

The key condition is:

> paddle behavior genuinely arises from the fixed neural simulation responding to visual input.

---

# 65. What failure looks like

The project has failed conceptually if:

```text
paddle movement is mostly a hidden ball tracker
```

or:

```text
the neural output is decorative while another controller does the work
```

It has **not** failed merely because:

```text
the fly is bad at Pong
simulation is slower than real time
the full graph needs edge pruning
the first decoder candidate is silent
```

Those are engineering outcomes, not conceptual failures.

---

# 66. Decision tree for the implementing AI

Use this exact priority.

```text
Can compact ~165k / >=5-synapse graph load comfortably?
│
├── yes
│   ↓
│   Can visual input propagate downstream?
│   │
│   ├── yes
│   │   ↓
│   │   Can a bilateral DN readout provide direction?
│   │   │
│   │   ├── yes → build V0
│   │   │
│   │   └── no  → screen other bilateral DNs
│   │
│   └── no
│       ↓
│       lower threshold >=4, then >=3
│
└── no
    ↓
    improve representation / increase threshold
    ↓
    if still no:
    build visual-to-descending subgraph
```

After V0:

```text
Does V0 produce genuine closed-loop paddle behavior?
│
├── yes → duplicate dynamic state → V1
└── no  → debug vision/connectome/readout
          do NOT add an AI Pong controller
```

---

# 67. Final instruction to the implementation agent

Prioritize the following in order:

1. fit the project comfortably on the local M2/8 GB machine
2. preserve a genuine visual → connectome → motor pathway
3. keep the motor mapping fixed and transparent
4. get one neural paddle working
5. close the loop in V0
6. duplicate only dynamic neural state
7. build V1
8. record deterministic runs
9. render them cleanly
10. stop before adding extra features

The project should remain conceptually simple:

> A Pong ball becomes a visual stimulus.  
> The stimulus goes through a fly connectome simulation.  
> A bilateral neural signal moves a paddle.  
> Do that twice.  
> Let the two paddles play each other.

That is V1.

---

# 68. Non-negotiable constraints checklist

Before declaring the implementation complete, verify all of these:

- [ ] Entire workflow runs locally on the M2 MacBook.
- [ ] No cloud compute is required.
- [ ] No website is required.
- [ ] No RL or supervised training is used.
- [ ] No synaptic plasticity is used during Pong.
- [ ] One immutable graph is shared by both brains.
- [ ] Brain A and Brain B have independent dynamic state.
- [ ] Raw large connectivity tables are not loaded during normal simulation.
- [ ] Runtime graph uses compact numeric arrays.
- [ ] Edge threshold is recorded in provenance.
- [ ] Visual observation is egocentric and simple.
- [ ] Fly B's view is mirrored rather than using a different decoder.
- [ ] Motor decoder sees neural activity only.
- [ ] Motor decoder never reads ball/paddle coordinates.
- [ ] Pong environment sees actions only, not neural internals.
- [ ] V0 works before V1 is attempted.
- [ ] Offline simulation is allowed.
- [ ] Replay rendering is separate from simulation.
- [ ] Runs record their seeds and configuration.
- [ ] Public wording distinguishes biological wiring from engineered dynamics/readout.
- [ ] If a subgraph is used, public wording says so.
- [ ] The project is stopped at a clean V1 before adding unrelated features.
- [ ] Weight magnitude policy and input-drive form were fixed before Stage 3 and recorded in the manifest (§10.1).
- [ ] The kernel propagates spikes event-driven — outgoing edges of spiked neurons only — not a full-graph matvec per substep (§51.4).
- [ ] `data/` and `runs/` are gitignored; manifests and checksums are tracked (§6.1).
- [ ] Only the owner ran git/GitHub commands; agents left completed work uncommitted (AGENTS.md).

---

# 69. Minimal product definition

If time becomes limited, cut everything except this:

```text
1. preprocess compact MaleCNS graph
2. fixed visual target encoder
3. fixed neural dynamics
4. fixed bilateral motor readout
5. one-paddle V0
6. shared graph + second brain state
7. two-paddle V1
8. save run
9. local replay
```

Do not sacrifice the genuine neural path for polish.

The minimal final result can be one command that generates one match and one command that replays it.

That is enough to prove the idea.

---

# 70. Timeline and milestone gates (added in Revision 2)

Assumptions: AI-assisted implementation; the owner reviews and makes a **single git commit and push when the entire project is complete** (Revision 2.1 — no per-milestone commits). Build runs in four working sessions (Stages 1–3, 4–6, 7–9, 10–14); milestones below remain review gates, not commit points. Dates assume a Monday 2026-09-14 start. The scientific gamble is concentrated in Weeks 4–5; after the decoder freezes, the remaining work is engineering with bounded uncertainty.

| Week | Dates (2026) | Stages | Milestone / gate |
|---|---|---|---|
| 1 | Sep 14–20 | 1, 2 | Skeleton, configs, tests green; references cloned; neuPrint token; MaleCNS download started |
| 2 | Sep 21–27 | 2, 3 | **M1** — compact CSR graph + manifest; event-driven kernel steps deterministically; benchmark numbers known |
| 3 | Sep 28–Oct 4 | 4 | Retinotopic mapping adapted from WING and frozen; vision battery passes |
| 4 | Oct 5–11 | 5 | Downstream propagation; threshold ladder ≥5 → ≥4 → ≥3 if needed. **GO/NO-GO gate** |
| 5 | Oct 12–18 | 6 | Decoder screened (DNa02 first) and frozen. **M2** — signed directional readout exists |
| 6 | Oct 19–25 | 7, 8 | **M3** — rectangle test passes; V0 one-paddle Pong closes the loop |
| 7 | Oct 26–Nov 1 | 8, 9 | V0 acceptance criteria incl. black-screen sanity (§33); recorder + determinism test |
| 8 | Nov 2–8 | 10, 11 | Replay renderer; two brain states on one shared graph |
| 9 | Nov 9–15 | 12 | **M4** — first fly-vs-fly match offline; V1 acceptance criteria (§58) checked |
| 10 | Nov 16–22 | 13 | Spectator overlay: score, eye views, L/R rates, command, raster strip |
| 11 | Nov 23–29 | 14 | Seed sweep for a legible run; final verification against §68; README wording (§61–62). **M5: project complete — stop at V1.** |

Contingency:

- Weeks 4–5 NO-GO (no directional signal): follow the §52 failure ladder and the §66 decision tree before anything else. Budget +1–2 weeks there.
- Subgraph fallback triggered (§53): add roughly 2 weeks and update the public wording.
- Full-time effort compresses the calendar roughly 2.5×: launch around mid-October.

Wall-clock compute expectations (machine time, not human time): preprocessing is a one-time run of minutes to hours; `benchmark_graph.py` decides live preview vs. offline mode; expect every V1 match to run offline in tens of minutes to a few hours.
