# Decision record

Decisions that deviate from `PLAN.md` as written, with the calibration-battery
evidence that forced them. Nothing here was decided from Pong outcomes
(PLAN §54); every number below comes from fixed-battery runs in
`data/calibration/` (gitignored) whose manifests record the exact effective
configs. All batteries: full MaleCNS graph unless stated, seeds 1042 + 2042,
`input_lowpass_ms` 30, `dark_on_background`, Poisson background 150 Hz x gain 4
(config/brain.yaml, frozen).

## D1 — The descending-neuron readout (PLAN §21) is refuted; adopt a
### visual-pathway readout (Revision 2.2, owner decision 2026-09-13)

**Decision.** Stage 6 no longer reads the steering signal from descending
neurons. The decoder population is drawn from visual-pathway neurons 1–2 hops
downstream of the strongest lamina carriers of the left/right signal. The §23
decoder formula, the §22 screen machinery, and the §24 API boundary are
unchanged. Public wording stays honest (PLAN §61/§62): the readout is a fixed
bilateral rate decoder over connectome neurons; "descending" is dropped from
the description of the readout.

**Evidence (three independent refutation points).**

1. *Full-graph descending-neuron layer carries no reproducible position signal
   while the visual pathway does* — hop diagnostic
   (`vision_battery_20260913_163054_hop_probe_drive12x12/hop_diagnostic.json`,
   full graph, 3 s held targets, drive 12x12):
   - Descending neurons (n=1,314): cross-seed differential correlation
     **0.059**; sign-consistency 38/70 at chance (sign-flip null p=0.285).
   - Neurons 1 hop downstream of the 21 strongest lamina carriers (n=208):
     correlation **0.999**, 10/10 sign-consistent (p=0.003).
   - Neurons 1–2 hops downstream (n=5,188): correlation **0.995**,
     61/70 sign-consistent (p=0.0005).
   - Lamina carriers themselves (n=2,445 active 1,743): correlation 0.69;
     60/61 of the >=0.5 Hz both-seed carriers sign-consistent (p=0.0005).
2. *Subgraph descending neurons are starved* — §53 subgraph runs
   (`vision_battery_20260913_164401_sub_probe_drive4x4`,
   `..._sub_probe_drive12x12`): per-DN C-vs-D differentials are **exactly
   zero** (mean |signal| 0.0 Hz, 0 both-seed carriers, swing 0.0 Hz); the
   full-battery rerun on the subgraph
   (`vision_battery_20260913_165203_sub_full_drive12x12_tau30`) gives
   differential cross-seed correlation ~1e-16 and lateralization shuffle
   p=0.16. A descending readout on the §53 subgraph is structurally dead.
3. *Descending-neuron response is drive-insensitive* — raising the visual
   drive 8x moved the mean |per-DN left-vs-right differential| only
   **0.083 -> 0.093 Hz** (`vision_battery_20260913_114928_iter3_holds600_tau30`
   at drive 4x4 vs `vision_battery_20260913_142507_full_drive12x12_tau30` at
   12x12), both far below the same-stimulus cross-seed null (~0.66 Hz) and the
   0.5 Hz criterion. The failure is in the connectivity, not the stimulus
   strength.

**Constraints honored.** The decoder still reads connectome neural activity
only (§24); the candidate population, center_bias, and response_scale were
frozen from fixed left/center/right battery screens (§22/§55), never from
Pong outcomes; the neural kernel (§51) and Pong physics were not modified.

## D2 — §52-D ladder exhausted (edge-threshold NO-GO at ms4/ms3)

Lowering the pruning threshold (>=5 -> >=4 -> >=3 synapses) did not rescue the
descending readout; the ladder is exhausted and `data/processed_subgraph/`,
`data/processed_ms4*`, `data/processed_ms3*` are not used by the shipped
configuration:

- ms4 probe (`vision_battery_20260913_151258_probe_ms4_drive12x12_tau30`):
  45 qualifying DNs but signal 0.148 Hz < null 1.228 Hz (`signal_exceeds_seed_null: False`).
- ms4 full battery (`vision_battery_20260913_152248_full_ms4_drive12x12_tau30`):
  4 qualifying DNs, GO FAIL.
- ms3 probe (`vision_battery_20260913_160951_probe_ms3_drive12x12_tau30`):
  55 qualifying DNs but signal 0.177 Hz < null 1.242 Hz — the apparent
  qualifying counts are chance selections above the noise floor (the
  iteration-2/3 false-positive lesson).
- Baseline for comparison, full graph >=5
  (`vision_battery_20260913_142507_full_drive12x12_tau30`): 3 qualifying DNs,
  GO FAIL; network sanity in band (~3.8 Hz).

## D3 — §53 subgraph fallback evaluated and rejected

The §53 visual-to-descending subgraph (1.55 M edges / 64.4k neurons,
`vision_battery_20260913_165203_sub_full_drive12x12_tau30` and the two
`..._sub_probe_*` batteries) starves its descending layer (exact-zero
differentials, D1 point 2) and FAILs every GO check. The project ships the
**full graph** (6.24 M edges / 166,700 neurons), which fits the 8 GB M2 with
the event-driven kernel; the honest-wording rule of §53 is therefore applied
through D1's readout change instead ("visual-pathway readout", not "full
165k-neuron brains decide").

## D4 — Frozen visual readout population (Revision 2.2 implementation)

The candidate population was frozen from calibration data only, BEFORE the
§22 left/center/right screen:

- Source: hop diagnostic
  `vision_battery_20260913_163054_hop_probe_drive12x12` (drive 12x12, 3 s
  holds, full graph); carriers = the 21 lamina neurons with sign-consistent
  |d| >= 1 Hz in `vision_battery_20260913_142507_full_drive12x12_tau30`.
- Definition: neurons in the 1-hop or 2-hop downstream sets of those carriers
  (`x_hop1` n=208 / `x_hop2` n=5,188; union 5,213) that (a) have an L/R side
  assignment (`side` = coalesce(somaSide, rootSide), the same convention used
  for descending neurons), (b) have a C-vs-D plateau differential (last 50% of
  each 3 s hold) of the SAME sign in both seeds with min |d| >= 0.5 Hz.
- Result: **65 candidates — 23 left, 42 right** (both sides >= the 10/side
  target). Saved with provenance in
  `data/processed/decoder_population_candidates.json`; the §22 screen then
  selects the final bilateral populations per battery (see
  `data/calibration/decoder_calibration_*/decoder_calibration_report.json`).

## D5 — Closed-loop neural baseline set to the calibration baseline
### (config/brain.yaml background 150 Hz x gain 4; owner-approved 2026-09-13)

`config/brain.yaml` still carried the Stage 3-era default
`background_rate_hz: 0.0` (OFF), while EVERY Stage 5/6 calibration battery ran
the Poisson background 150 Hz x gain 4 via CLI override (recorded in each
`battery_manifest.json` `config.brain_effective`). With the background OFF the
closed loop runs a different neural baseline than the one the frozen values
were calibrated on: a recorded smoke run (`runs/20260913_174936_smoke_off`)
shows both decoder populations at exactly 0.0 Hz for the whole run and a
constant action 0.3469 = tanh(center_bias/response_scale) — a dead loop.

Per PLAN §39 ("only use neural noise if it belongs to the chosen neural
baseline") the background at 150 Hz x gain 4 IS the chosen baseline (selected
only from the fixed calibration batteries, never from Pong outcomes), so the
owner approved setting `background_rate_hz: 150.0`, `background_gain: 4.0` in
`config/brain.yaml` at the Revision 2.2 freeze. This is a config-freeze
completion, not a parameter change: the closed loop now runs the exact
baseline recorded in every battery manifest.

Post-fix verification (sanity check only, no tuning): a 20 s recorded V0 run
(`runs/20260913_175348_smoke20`) shows non-constant, side-dependent actions —
action range [-0.97, +0.95] (std 0.46), both decoder populations dynamic, and
corr(target, rate_right - rate_left) positive and rising with lag
(+0.15 at 0 ticks -> +0.30 at 16 ticks), i.e. the readout tracks the target
with the expected ~150 ms smoothing delay; mean action is higher for
above-paddle targets (+0.14) than below-paddle targets (+0.03).
