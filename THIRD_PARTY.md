# Third-party references and attribution

**Status: final (Revision 2.2, 2026-09-13).** One adaptation has entered the tree (below). Per PLAN §6.1,
reference repositories are cloned to a scratch directory *outside* this repository;
each adaptation's license and attribution is recorded here before it enters the tree.

| Repository | License | Dataset | What we may take |
|---|---|---|---|
| `jaredpalmer/fly-dating-app` (WING) | MIT | MaleCNS v1.0 | MaleCNS data loading; retinotopic pixel→photoreceptor mapping (3,335 R1–R6 + 811 R8 wired) — basis for the visual input pathway (PLAN §17 Option A) — **adapted, see notice below** |
| `philshiu/Drosophila_brain_model` | MIT | FlyWire v630/v783 | Published, tested Brian2 LIF kernel and graph handling — primary kernel design reference |
| `eonsystemspbc/fly-brain` | GPL-2.0+ | FlyWire v783 | Whole-brain LIF with multi-simulator benchmarks — design reference only; **no code copying** unless this project becomes GPL |
| `snedea/flybrain` | MIT | FlyWire v783 | Event-driven LIF kernel running 139k neurons in real time — proof of the event-driven architecture (PLAN §51.4) |
| `nftechie/flm` | MIT | MaleCNS v1.0 | A second MaleCNS loading path; a published negative result worth reading |

## Adapted code — WING retinotopic photoreceptor mapping (Stage 4, PLAN §17 Option A)

- **Upstream files adapted** (scratch clone, not redistributed):
  `jaredpalmer/fly-dating-app` → `flywirehead/neural/prepare.py` (R1–R6 column
  inference: modal `(assignedOlHex1, assignedOlHex2)` vote over all contacts onto
  hex-annotated L1/L2/L3 anchors; axial hex embedding `x = hex1 - 0.5*hex2`,
  `y = (sqrt(3)/2)*hex2`; per-eye min–max normalization; overlapping left/right
  display viewports u ∈ [0, 0.60] / [0.40, 1.00] with the right eye mirrored) and
  `flywirehead/neural/visual.py` (R8p/R8y column votes over all contacts onto any
  hex-annotated target; R8 fitted into the R1–R6 per-eye bounds).
- **Where it lives here:** `flypong/vision/retina.py`
  (`infer_column_votes`, `build_visual_input_map`, `Retina`) — reimplemented and
  adapted for this project's panoramic single-fly visual field (`vf_x = 2u - 1`),
  with documented deviations (deterministic modal-vote tie-breaking,
  contact-count vote weights for R8 — proportional to WING's `abs(weight)` votes —
  synthesized-intensity sampling without WING's sRGB transfer). See the module
  docstring for the full scheme and deviation list.
- **Upstream license:** WING carries no top-level license; the neural modules are
  adapted by WING from `nftechie/stonkfly` under the MIT license, notice preserved
  in WING's `licenses/stonkfly-MIT.txt` and reproduced here as required:

  > MIT License
  >
  > Copyright (c) 2026 nftechie and DOOMFLY contributors
  >
  > Permission is hereby granted, free of charge, to any person obtaining a copy
  > of this software and associated documentation files (the "Software"), to deal
  > in the Software without restriction, including without limitation the rights
  > to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  > copies of the Software, and to permit persons to whom the Software is
  > furnished to do so, subject to the following conditions:
  >
  > The above copyright notice and this permission notice shall be included in all
  > copies or substantial portions of the Software.
  >
  > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  > IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  > FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  > AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  > LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  > OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  > SOFTWARE.

- **Verification against annotations:** our rebuild reproduces WING's published
  counts exactly on MaleCNS v1.0 minconf-0.5 — 3,335 of 3,377 R1–R6 mapped
  (42 without hex-annotated L1/L2/L3 anchor contacts) and 811 of 811 R8p/R8y
  mapped; frozen in `data/processed/visual_input_map.parquet` with the sha256
  pinned in `data/processed/graph_manifest.json` (`visual_input_map` key).
  The mapping is frozen before any Pong evaluation and never learned from Pong
  score (PLAN §17, §54).

## License rules (PLAN §11)

- MIT-licensed repositories may be copied with attribution recorded here; preserve license
  notices.
- The GPL-2.0+ repository is read-for-design only.
- No forks of reference repositories; clone and credit.
- Never copy: game-specific controllers, reinforcement learning, plasticity, reward, training,
  or game-specific action mappings.
