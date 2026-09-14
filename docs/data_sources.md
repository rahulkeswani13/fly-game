# MaleCNS v1.0 data sources — verified 2026-09-12

Verified against the official download page (https://male-cns.janelia.org/download/),
live Google Cloud Storage HEAD requests, the two small feather files themselves
(annotations + neurotransmitters, downloaded and inspected), and three independent
reference implementations (jaredpalmer/fly-dating-app "WING", nftechie/flm, both of
which pin identical URLs and SHA-256 hashes).

Official page: **MaleCNS connectome** — Janelia FlyEM / Univ. of Cambridge Zoology /
MRC LMB / Google Research. Data license **CC BY 4.0**. Paper: Cell (2026),
`S0092-8674(26)00942-6` (doi 10.1016/j.cell.2026.08.015). Site also links a Cell Type
Explorer (https://reiserlab.github.io/celltype-explorer-drosophila-male-cns) and
neuronbridge.janelia.org.

All seven bulk files are Apache Arrow Feather (IPC) tables hosted on a **public
Google Cloud Storage bucket** at:

```
https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/<FILE>
```

Plain `curl` works: no auth, no signed URL, HTTP 200 with `content-length` reported.

---

## (a) Verified download table

| File | URL (append to base above) | Bytes | Content |
|---|---|---|---|
| body-annotations-male-cns-v1.0-minconf-0.5.feather | (base) + `body-annotations-male-cns-v1.0-minconf-0.5.feather` | 14,483,314 | Curated neuron annotations: classes, types, sides, status (36 columns, 211,577 rows incl. glia/orphans) |
| body-neurotransmitters-male-cns-v1.0.feather | (base) + `body-neurotransmitters-male-cns-v1.0.feather` | 43,282,834 | Aggregate neurotransmitter predictions per segmented body (10 columns, 1,835,518 rows) |
| connectome-weights-male-cns-v1.0-minconf-0.5.feather | (base) + `connectome-weights-male-cns-v1.0-minconf-0.5.feather` | 1,051,241,946 | Segment-to-segment connection strengths ("the full connection graph"): `body_pre`, `body_post`, `weight` (all int64), **151,856,684 rows** (schema read directly from the file's Arrow footer) |

**Total for the three needed files: 1,109,008,094 bytes = 1.109 GB (1,057.6 MiB)** — consistent with PLAN.md §4's "on the order of roughly 1.2 GB".

Files explicitly NOT needed (PLAN §4 forbidden list):

| File | Bytes | Why skip |
|---|---|---|
| body-stats-male-cns-v1.0-minconf-0.5.feather | 778,062,826 | Per-segment synapse-count summaries; derivable from connectome-weights |
| syn-points-male-cns-v1.0-minconf-0.5.feather | 12.7 GB | Per-synapse coordinates |
| syn-partners-male-cns-v1.0-minconf-0.5.feather | 6.8 GB | Partner point tables |
| tbar-neurotransmitters-male-cns-v1.0.feather | 2.7 GB | Per-T-bar NT probabilities |

### Checksums

The official page publishes **no checksums**. GCS object headers carry MD5 and CRC32C
(usable for verification); additionally WING (`flywirehead/neural/sources.lock.json`)
and flm (`scripts/prepare_graph.py`) independently pin identical SHA-256 hashes:

| File | SHA-256 | Status |
|---|---|---|
| annotations | `2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2` | **Verified by us** (`shasum -a 256` after download, 2026-09-12) |
| neurotransmitters | `95c9289220663abeb3409f3ad9e5a7f8a53f8093f5139d15502cd08da8879621` | **Verified by us** |
| connectome-weights | `e35da783d1c686b2b58b3b87cd6a403ae43bfcfba8bff28e08ef752c1a56afc1` | Two independent repos agree; verify at download time by hashing while streaming |

GCS-header MD5s (hex, from `x-goog-hash`, 2026-09-12): annotations
`50a7718770c57220f160ba4f431ab89e`; neurotransmitters
`3d842b12fe5c49eefade528d7dd24a1f`; connectome-weights
`f30e9dcca25cfd021bf1e7b3d975599e`; body-stats `404c3349c28580148e16815eb99f382a`.

### Connections-file scale notes (verified)

- Raw file rows: 151,856,684 (includes glia, orphan fragments, unannotated pieces).
- After keeping only rows whose BOTH endpoints are among the 166,700 retained neurons:
  **25,582,938 directed edges / 124,177,617 synaptic contacts** (asserted by both
  WING `flywirehead/neural/connectome.py` and flm `scripts/prepare_graph.py`).
- `weight` = number of synaptic contacts for that directed pair (min pre/post synapse
  confidence 0.5). Autapses are included in the released file.
- Both reference repos stream the file record-batch by record-batch via
  `pyarrow.ipc.open_file(pa.memory_map(...))` — never materialize the whole table
  (PLAN §9 memory safety requires the same).

---

## (b) Annotation schema notes

Verified by opening `body-annotations-male-cns-v1.0-minconf-0.5.feather`
(211,577 rows x 36 columns).

### Key columns

| Column | Notes |
|---|---|
| `bodyId` | int64 primary key; join key for NT (`body`) and edges (`body_pre`/`body_post`) |
| `type` | **cell type** (clean string, e.g. `R1-R6`, `R8p`, `DNa02`, `DNp01`). `None` for untyped |
| `instance` | type + side/alias suffix, e.g. `DNa02_R`, `DNa01(VES006)_L` — display only; use `type` + `somaSide` instead of parsing this |
| `superclass` | snake_case, e.g. `descending_neuron`, `ol_sensory`, `ol_intrinsic`, `cb_intrinsic`, `vnc_intrinsic`, `visual_projection`, `ascending_neuron`, `vnc_motor`, `visual_centrifugal`, …; `None` for unannotated |
| `class` | finer label; photoreceptors have `class = visual` |
| `subclass` | e.g. `xl` (DNa02/DNa01/DNp09), `xn` (DNp11/DNp13/DNp20/MDN), `lt` |
| `somaSide` | `L` (75,215) / `R` (75,119) / `M` (392) / None — main side column |
| `rootSide` | `L` (7,802) / `R` (9,723) / `unknown` — set mainly on sensory neurons; **photoreceptors use this for eye side** |
| `status` | `Traced` 165,122 / `Orphan` 15,925 / `Glia` 11,864 / `Unimportant` 10,751 / `Assign` 1,832 / `Anchor` 611 / None 5,472 |
| `statusLabel` | finer tracing quality: `Roughly traced`, `Reviewed`, `Prelim Roughly traced`, … |
| `assignedOlHex1`, `assignedOlHex2` | optic-lobe hexal column coordinates (the retinotopic anchors WING uses) |
| others | `flywireType`, `mancType`, `mancBodyid` (cross-dataset links), `hemibrainType`, `itoleeHl`, `trumanHl`, `hemilineage`-style fields, `entryNerve`, `exitNerve`, `somaLocation`, `dimorphism`, `vfbId`, `group`, `supertype` |

### Retention rule (matches WING and flm exactly)

```
retained = superclass.notna() & (superclass != "") & (status != "Glia")
```

We verified this yields **exactly 166,700 neurons** — the PLAN §4 number.

### Photoreceptors (exact strings, verified)

| `type` string | Rows (retained) | Notes |
|---|---|---|
| `R1-R6` | 3,377 | WING maps 3,335 of these (42 lack L1/L2/L3 column anchors). superclass `ol_sensory`, `class` `visual` |
| `R8p` | 330 | pale R8 |
| `R8y` | 481 | yellow R8; `R8p`+`R8y` = **811** = WING's R8 count |
| `R8_unclear` | 442 | not used by WING |
| `R7R8_unclear` | 85 | not used |
| `R8d` | 76 | dorsal R8, not used by WING |
| `ExR8` | 4 | extra R8, not used |

There is no plain `R8` type and no `R1-R6 photoreceptor` string — the exact strings are
`R1-R6`, `R8p`, `R8y` (plus the `*_unclear`/`R8d` variants if ever needed).

- Eye side for photoreceptors: `rootSide` (R1-R6: R 2,265 / L 1,112; their `somaSide`
  is mostly None). Retinal position: `assignedOlHex1/2` on their targets (see (c)).

### Descending neurons (verified)

- Identified by `superclass == "descending_neuron"` (1,314 cells + 2 `descending_neuron_tbc`).
- `class` is None for DNs; `subclass` splits them (`xl`, `xn`, ...). `type` gives the class:
  `DNa01`, `DNa02`, `DNp09`, `DNp11`, `DNp13`, `DNp20`, `DNg*`, `DNge*`, `MDN`, ...
- **DNa02: exactly 2 cells** — bodyId `10360` (`DNa02_R`, somaSide `R`) and bodyId
  `523769` (`DNa02_L`, somaSide `L`), both `Traced` / `Prelim Roughly traced`,
  subclass `xl`. Both have NT `ground_truth = acetylcholine` (excitatory).
- DNa01 instances carry an alias: type `DNa01`, instance `DNa01(VES006)_L/_R`.
- MDN has 4 rows (`MDN_L` x2, `MDN_R` x2 — side-split fragments); if using MDN, keep
  that in mind for the decoder population.
- WING's fixed readout candidate list (PLAN §21 context): `DNa02`, `DNp09`, `MDN`,
  `MN9`, `DNp20`, `DNpe017` (all present as `type` strings).

### Neurotransmitter table (`body-neurotransmitters-male-cns-v1.0.feather`)

10 columns, one row per segmented body (1,835,518 rows — join on `body` == `bodyId`):

| Column | Notes |
|---|---|
| `body` | int64 join key |
| `cell_type` | type string (matches annotations `type`) |
| `predicted_nt`, `predicted_nt_confidence` | per-neuron aggregate prediction + confidence |
| `ground_truth` | known NT where experimentally established (rare) |
| `celltype_predicted_nt`, `celltype_predicted_nt_confidence`, `celltype_total_nt_predictions` | consensus across the cell type |
| `consensus_nt` | **final consensus value to use** (WING uses this) |

`consensus_nt` values (counts): `unclear` 1,671,117 / `acetylcholine` 104,193 /
`glutamate` 29,443 / `gaba` 22,196 / `histamine` 8,024 / `dopamine` 396 /
`octopamine` 101 / `serotonin` 48.

WING's sign policy (`flywirehead/neural/transmitters.py`): `acetylcholine` → +1;
`gaba`, `glutamate`, `histamine` → −1; anything else (missing / conflicting /
modulator-only / `unclear`) → ambiguous, sign +1 by parameter, flagged uncertain.
Values may be comma-separated co-transmitter lists; tokens are lowercased.

---

## (c) Reference repo notes

All cloned (shallow) to `/Users/rahulkeswani/Documents/GitHub/scratch-fly-refs/`
(outside this repo, per PLAN §11).

### jaredpalmer/fly-dating-app ("WING") — MaleCNS v1.0

- License: **no top-level LICENSE file and no `license` field in pyproject.toml**;
  `THIRD_PARTY.md` states the `flywirehead/neural/` modules (the code we care about)
  are adapted from nftechie/stonkfly under MIT, notice preserved in
  `licenses/stonkfly-MIT.txt` ("Copyright (c) 2026 nftechie and DOOMFLY contributors").
  Record attribution in THIRD_PARTY.md accordingly.
- MaleCNS source registry + locks: `flywirehead/neural/datasets.json` (URLs, node/edge
  policies), `flywirehead/neural/sources.lock.json` (sha256), `flywirehead/upstream.json`.
- **Data loading / schema**: `flywirehead/neural/connectome.py` — reads the three
  feathers, retention rule, exact-ID handling (never floats), streaming record-batch
  edge indexing (`body_pre`,`body_post`,`weight` → CSR-ready uint32 arrays + loss stats).
- **Retinotopic R1-R6 mapping** (the PLAN §17 Option A basis):
  `flywirehead/neural/prepare.py` — `receptor = a.type.eq("R1-R6")`; infers each
  photoreceptor's ommatidial column from the modal (`assignedOlHex1`, `assignedOlHex2`)
  of ALL its contacts onto L1/L2/L3 anchors; axial hex grid → per-eye normalized UV
  viewports (L: x∈[0,0.60], R mirrored x∈[0.40,1.0]); writes `graph.npz` with
  `retina` (indices), `uv`, `hexes`, `confidence`, plus `lamina` = types L1/L2/L3/L5
  and readout list. Output manifest reports `retina_total` / `retina_mapped`.
- **R8 mapping**: `flywirehead/neural/visual.py` — `type.isin(["R8p","R8y"])`, column
  votes from outgoing contacts to any hex-annotated target; R8p→Blue channel,
  R8y→Green; R8→aMe12 sign correction; sRGB→linear transfer + Michaelis-Menten drive.
- **Event-driven LIF kernel**: `flywirehead/neural/kernel.cpp` (compiled at runtime)
  + `flywirehead/neural/state.py` (state arrays incl. 1.8 ms delay ring buffer) +
  `flywirehead/neural/brain.py` (drive form: retina `30*L/(0.02+L)`, lamina bias 12,
  dt = 0.1 ms). Kernel: lazy exact subthreshold evolution (skips neurons whose v AND
  current AND asymptotic drive are below threshold −45 mV), spikes propagate only from
  the queued spiked neurons into `g[j] += weight[e]`, active-list compaction, 2.2 ms
  refractory, alpha synapse (tau 5 ms, membrane 20 ms), weight = contact count ×
  NT sign × 0.275 (`prepare.py` line ~28).
- Scale claims verified in repo: 166,700 neurons, 25,582,938 directed connections,
  3,335 mapped R1-R6 + 811 mapped R8 (`docs/validation.md`, `tests/test_full_connectome.py`).

### philshiu/Drosophila_brain_model — FlyWire v630/v783, Brian2

- License: MIT ("Copyright (c) 2023 Philip Shiu and Nico Spiller").
- **Primary kernel reference**: `model.py` — Brian2 LIF, Kakaria & de Bivort 2017
  constants: `v_0 = v_rst = -52 mV`, `v_th = -45 mV`, `t_mbr = 20 ms`; alpha synapse
  `dg/dt = -g/tau`, `tau = 5 ms` (Jürgensen 2021); refractory `t_rfc = 2.2 ms`
  (Lazar 2021); delay `t_dly = 1.8 ms` (Paul 2015); `w_syn = 0.275 mV` per synapse;
  `on_pre='g += w'`; reset also zeroes g. Input drive: `PoissonInput(rate=150 Hz,
  weight=w_syn*f_poi, f_poi=250)` on selected neurons (rfc=0 for driven cells).
- **Weight matrix build**: `model.py` `create_model()` — reads a FlyWire connectivity
  parquet, `syn.connect(i=Presynaptic_Index, j=Postsynaptic_Index)`,
  `syn.w = df_con['Excitatory x Connectivity'] * w_syn` — i.e. the sign convention is
  baked into the precomputed `Excitatory x Connectivity` column of the parquet
  (male CNS has no such column; for MaleCNS use the NT sign policy instead, as WING does).
- Data shipped in-repo: `Connectivity_783.parquet` (100 MB), `Completeness_783.csv`,
  plus v630 variants. Mapping Brian index ↔ FlyWire ID via completeness CSV index
  (`run_exp`, `construct_dataframe`).

### snedea/flybrain — FlyWire v783, browser/WASM-style event-driven JS

- License: `license.md` is MIT but with template placeholders ("Copyright (c) [2017]
  [Seth Miller]") — inherited from fork parent heyseth/worm-sim (C. elegans sim).
  Treat as MIT with unclear attribution; prefer not copying text.
- **Event-driven kernel**: `js/sim-worker.js` `tick()` — per tick: (1) decay V and
  refractory only over `groupActive` neuropil groups; (2) propagate
  **only from neurons with `fired[i]`** over CSR (`rowPtr`, `colIdx`, `values`):
  `V[target] += values[j]` and mark target groups active; (3) threshold/reset.
  Inactive groups decay to zero and are deactivated after a cooldown; any spike into
  or stimulation of a group re-activates it. This is the PLAN §51.4 architecture
  proven at 139,255 neurons in real time (readme).
- Graph loading: `js/connectome.js` (builds CSR from FlyWire export).

### nftechie/flm — MaleCNS v1.0, second loading path (frozen-graph LM readout)

- License: MIT ("Copyright (c) 2026 Alex Wormuth"); `THIRD_PARTY_NOTICES.md` present.
- **`scripts/prepare_graph.py`** — independently pins the same annotation + edges URLs
  and sha256 hashes; same retention rule; `assert len(ids) == 166700`,
  `assert len(pre) == 25582938 and count.sum() == 124177617` (useful as our own
  acceptance assertions); weight normalization: unsigned contact counts divided by
  total incoming contacts per neuron (CSR row = postsynaptic); streams record batches
  memory-mapped. `flm/paths.py` for layout. Published experiment: frozen 166,700-node
  graph + small trained adapter; useful reading, not a controller to copy.

### eonsystemspbc/fly-brain — FlyWire v783, multi-backend benchmarks

- License: **GPL-2.0** — read-for-design only, no code copying (PLAN §11).
- `main.py` + `code/benchmark.py` orchestrate Brian2 CPU / Brian2CUDA / PyTorch /
  NEST GPU / GeNN / Brian2GeNN runs (durations 0.1–1000 s) of the Shiu-style LIF
  model; per-backend runners `code/run_*.py`; model in `code/paper-phil-drosophila/model.py`.
  Benchmark result CSVs in `data/benchmark-results.csv` — useful for picking dt/backend
  expectations, not for code.

---

## (d) neuPrint fallback

- Server: https://neuprint.janelia.org/ — dataset **`male-cns:v1.0`** (public read-only
  snapshot; the site's download page names it directly).
- Python: `pip install neuprint-python`;
  `Client("https://neuprint.janelia.org", dataset="male-cns:v1.0", token=TOKEN)`;
  `fetch_neurons` / `fetch_adjacencies` can export exactly our three tables.
- Token: create a neuPrint account, then Account page (neuprint.janelia.org → account
  icon → Account) to copy the long-lived token. (R route: natverse `malecns` /
  `neuprintr` uses `NEUPRINT_TOKEN` in `.Renviron`; Clio write-access token expires
  ~3 weeks and is NOT needed for neuPrint reads.)
- Use for targeted queries (photoreceptor IDs, DNa02 partners) or as fallback if GCS
  is unreachable; prefer the static bulk files (PLAN §4).

---

## (e) Risks / unknowns

1. **connectome-weights sha256 not independently verified by us** (1.05 GB exceeds the
   50 MB download rule here). Mitigation: hash while streaming during Stage 2 download
   and compare to the value above (two independent repos agree).
2. **151.9M raw edge rows vs 25.6M neuron-only edges.** The released file includes all
   segments. Preprocessing must stream record batches and filter both endpoints to the
   166,700 retained IDs (both references do exactly this). Do not `pd.read_feather`
   the whole file (PLAN §9).
3. **Photoreceptor mapping is inferred, not measured.** R1-R6 columns come from modal
   contacts onto L1/L2/L3; 3,377 R1-R6 exist but WING maps 3,335 (42 without anchors);
   R8 columns are votes. PLAN §17 already requires freezing this mapping; verify the
   manifest's `retina_mapped`/`projection_confidence` numbers against WING's
   (3,335 / 811) before freezing.
4. **Side columns differ by neuron kind.** Use `somaSide` for central neurons (DNa02_L/R
   etc.) but `rootSide` for photoreceptors/sensory (somaSide mostly None there).
5. `unclear` dominates consensus_nt (1.67M of 1.84M rows, but among traced neurons most
   typed cells have a prediction). Expect a sizeable `unclear` share among the 166,700;
   WING's policy (default sign +1, flagged uncertain) must be a documented choice.
6. **MDN has 4 fragment rows** (2xL, 2xR); decoder populations should aggregate by
   `type`+side, not assume one cell per side.
7. The official page publishes no checksums and no data dictionary; column semantics
   above come from inspecting the files themselves plus WING/flm code. The Cell Type
   Explorer site can serve as a human-readable cross-check of type names.
8. WING repo licensing is MIT only via the stonkfly lineage notice (`licenses/stonkfly-MIT.txt`,
   `THIRD_PARTY.md`) — no root LICENSE file. Attribution to nftechie/stonkfly and
   DOOMFLY contributors must be preserved if we adapt kernel.cpp / prepare.py.
9. GCS objects are versioned by generation (e.g. edges `x-goog-generation 1780494887545976`,
   last-modified 2026-06-03/08). If the bucket is ever re-published, hashes change —
   always re-verify before hashing into a frozen manifest.
