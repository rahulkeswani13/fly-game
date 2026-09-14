# Handoff — fly-game (fly-vs-fly Pong via MaleCNS connectome)

Written 2026-09-13 ~21:00 by the orchestrator session. Owner ran out of time mid-Stage-9.
Read first: `/Users/rahulkeswani/Documents/GitHub/fly-game/AGENTS.md` and `PLAN.md`
(Revision 2.2 note at top). Durable project handoff: `docs/HANDOFF.md` in the repo.
This doc covers only what happened AFTER `docs/HANDOFF.md` was written.

## Objective
Complete PLAN.md (user goal: "complete the plan"): all 14 stages verified, §68 checklist
passing, a completed match replayable from one command, everything left UNCOMMITTED for
the owner (owner-only git).

## Non-negotiable red lines (owner-set)
- NEVER run git write commands (commit/push/add). Read-only git OK.
- NEVER tune/select anything based on Pong outcomes (PLAN §54). Calibration data only.
- Neural kernel (flypong/brain/ dynamics), frozen configs, and data/processed/ arrays: do not modify.
- Sim concurrency cap: 3 processes max (raised from 2 by owner 2026-09-13), memory < ~6 GB total.
- Owner is NON-TECHNICAL: explain in plain language, no jargon dumps. They approved the
  visual-circuit readout deviation explicitly (AskUserQuestion, 2026-09-13).

## Where the project stands (all paths relative to repo root)
- Stages 1–7 DONE and verified. Stage 6 note: descending-neuron readout was experimentally
  REFUTED; owner approved reading the steering signal from 45 visual-pathway neurons
  (docs/DECISIONS.md, PLAN Rev 2.2). Frozen: config/vision.yaml (dark_on_background,
  drive 12.0, gain 12.0, lowpass 30), config/decoder.yaml (center_bias −0.420168,
  response_scale 1.161064), data/processed/decoder_neurons.json (28 R / 17 L).
- Stage 7 rectangle test PASSED: runs/rectangle_20260913_194436 (r=+0.616 correct sign,
  L/R opposite velocities, blackout ratio 0.39). Playback:
  `.venv/bin/python scripts/rectangle_test.py runs/rectangle_20260913_194436 --play`
- Stage 8 V0 DONE: runs/20260913_200130_v0_normal (3000 ticks, hits=4 misses=14 serves=15)
  + blackout twin runs/20260913_202531... no — blackout twin is runs/20260913_200130_v0_blackout
  (hits=2 misses=17 serves=18). §32 analysis (saved, see below): 32.3 directional r=0.171
  p=8e-19; 32.4 action-identity r=0.991 (dev 2.7e-6); 32.5 closed-loop r=−0.560 p=1e-95;
  32.8 PASS (no game-difficulty changes made). §33: drive differs from tick 1;
  rates/action/paddle diverge tick 78; ball diverges tick 1053.
- Stage 10 replay DONE + verified: `scripts/render_run.py runs/20260913_200130_v0_normal`
  (headless: `--frames-out DIR --step 150`); §56.12 max dev 0.998 px / 20 frames.
  Verification artifacts rescued into
  runs/20260913_200130_v0_normal/acceptance_artifacts/ (v0_analysis.json, v0_replay_verify.json,
  assemble_acceptance.py, verify_replay.py).
- Stage 9 determinism: **NOT DONE.** The re-run (identical seeds 42/1001) was killed at
  ~34 min when the owner called time; its run dir runs/20260913_202531_v0_normal_rerun is
  EMPTY. Must be re-run from scratch (~45 min, 1 core).
- Docs half of Stage 14 DONE: README.md (honest wording, 2 placeholders marked
  `[TO-FILL-BY-FINAL-VERIFICATION]`), docs/HANDOFF.md, docs/STAGE68_AUDIT.md (25/26 PASS;
  item 16 "V0 works before V1" pending the acceptance report).
- pytest: 183 passed / 0 failed as of rectangle test. Re-verify after any change.

## Remaining work, in order (next session)
1. Determinism (Stage 9): re-run `scripts/run_v0.py` with identical seeds
   (--game-seed 42 --brain-seed 1001, name it clearly, --record), then sha256-compare its
   ticks.npz against runs/20260913_200130_v0_normal/ticks.npz — must be bit-identical (§32.7/§56.11).
2. Acceptance report: use
   runs/20260913_200130_v0_normal/acceptance_artifacts/assemble_acceptance.py
   (args: NORMAL BLACKOUT RERUN --pytest "<pytest line>") → writes the machine-readable
   §32 report; then run full pytest and record the line.
3. Stages 12–13 package (subagent): real V1 fly-vs-fly match
   (`scripts/run_v1.py --game-seed 42 --brain-a-seed 1001 --brain-b-seed 2001 --target-score 5 --record`),
   §58 criteria check, overlay verified on the real run (render_run.py spectator layout).
4. Stage 14 final: seed sweep — 2–3 seeds, only to confirm a legible representative run;
   keep seeds public; do NOT pick parameters by seed. Close §68 item 16, fill the two
   README placeholders with real numbers, update docs/STAGE68_AUDIT.md to 26/26,
   update docs/HANDOFF.md stage table, final report to owner.
5. Then STOP (PLAN §58 "stop V1", §67 item 10). Owner commits/pushes ONCE.

## Working model that produced the results
Main session = orchestrator only: dispatches self-contained stage packages to
general-purpose subagents (they read AGENTS.md + PLAN sections; never commit; report
back numbers), then verifies (pytest, spot-checks, artifact reads). Dispatch pattern and
all current-state context are in AGENTS.md. Run long sims via nohup + poll; beware that
TaskStop kills the agent's child sim processes too (lost ~34 min this way — start long
runs detached from the agent's process group if you may need to stop the agent mid-run).

## Doc inconsistencies noted (minor, for final package)
- runs/20260912_174749_demo_v1 is a stale pre-calibration demo (gitignored; owner may delete).
- PLAN §61 sample wording still says "descending-neuron readout" — superseded by
  docs/DECISIONS.md D1 + README; PLAN left unedited except the Rev 2.2 revision-block line.

## Suggested skills for the next agent
- `implement` — for dispatching the remaining stage packages to subagents.
- `verification-before-completion` — before claiming any stage/§68 item complete.
- `diagnosing-bugs` — if the determinism comparison or V1 match misbehaves.
- `handoff` — re-run at the very end if the owner needs another session cut.

## Completion Status (2026-09-13 ~22:00) — ALL STAGES COMPLETE
1. **Stage 9 Determinism Re-run:** COMPLETED. `runs/20260913_211607_v0_normal_rerun` (3,000 ticks, 60.00 s sim, 2113.3 s wall). SHA-256 of `ticks.npz` exactly matches `runs/20260913_200130_v0_normal/ticks.npz` (`5bf0ff1ffc1a12046d8a592ae9d165012fe790b708966c48f3bf1d674e08da39`). All array keys bit-identical.
2. **Acceptance Report:** COMPLETED. `docs/v0_acceptance_report.json` assembled; all §32 criteria PASS (`all_criteria_pass: true`, `game_difficulty_changes.applied: false`).
3. **Stage 12 V1 Match:** COMPLETED. `runs/20260913_211614_v1` (973 ticks, 19.46 s sim, 1386.7 s wall); score Fly A 3 — 5 Fly B (winner Fly B); 3 hits, 8 misses, 9 serves; independent dynamic states on single MaleCNS graph (`corr(action_A, action_B) = 0.0019`).
4. **Stage 13 Spectator Overlay:** COMPLETED & VERIFIED. Replay frames rendered without error (`/tmp/v1_replay_frames`).
5. **Stage 14 Final Audit & Docs:** COMPLETED. `README.md` placeholders filled with real metrics; `docs/STAGE68_AUDIT.md` at 26/26 PASS; `docs/HANDOFF.md` updated; all work left uncommitted in the working tree for the owner.
