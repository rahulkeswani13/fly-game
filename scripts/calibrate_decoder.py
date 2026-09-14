#!/usr/bin/env python
"""Calibrate and freeze the motor decoder without training (Stage 6; PLAN §22).

Presents left/center/right fixed visual targets to the neural model — either a
fresh B/C/D battery (identical machinery and frozen policy to
scripts/calibrate_vision.py) or an EXISTING vision battery directory via
``--from-battery`` (the §19 battery trials B_centered / C_side1_held /
D_side2_held ARE the §22 left/center/right targets).

Selection rules (FROZEN; decided only from this battery, never from Pong
outcomes — PLAN §22, §54):

1. DNa02 FIRST (§21): the bilateral DNa02 pair is usable iff both sides are
   active (mean plateau rate >= ACTIVITY_FLOOR_HZ), its signed bilateral
   response (rate_R - rate_L) separates left vs right target by
   >= GO_MIN_DIFF_HZ in EVERY seed replicate, and that separation exceeds the
   pair's same-stimulus cross-seed null. Otherwise fall through to the screen.
2. Screen (§22): per descending neuron, per seed, d = plateau rate(right
   target) - plateau rate(left target). A neuron qualifies iff d has the SAME
   SIGN in every seed and min |d| >= GO_MIN_DIFF_HZ (the §19 thresholds),
   and its mean plateau rate across C/D is >= ACTIVITY_FLOOR_HZ (the §22
   "extremely low activity" penalty). The decoder populations carry the SIGN
   in their membership because the §23 formula is fixed
   (signed = rate_right - rate_left):
     right_population = right-side qualifying neurons with d > 0
     left_population  = left-side  qualifying neurons with d < 0
   "Missing bilateral counterpart" penalty: both populations must be
   non-empty, else NO-GO.
3. Freeze (§23): center_bias = mean over seeds of the population signed
   activity on the CENTER target; response_scale = mean over seeds of
   (signed|right - signed|left) / 2 (the half-swing, so full-side targets map
   to tanh(+-1) after bias correction); smoothing_tau_ms from
   config/decoder.yaml (§23 start value, 100-200 ms). GO additionally
   requires the swing to be sign-consistent across seeds and to exceed the
   population same-stimulus cross-seed null, and |center_bias| < swing.

Outputs (only written when the criteria pass):
    data/processed/decoder_neurons.json   (SteeringDecoder schema + metadata)
    config/decoder.yaml                   (center_bias, response_scale filled)
Always:
    data/calibration/decoder_calibration_<ts>/decoder_calibration_report.json
    .../decoder_candidates.csv

Usage:
    python scripts/calibrate_decoder.py --from-battery <vision_battery_dir>
    python scripts/calibrate_decoder.py                 # run a fresh B/C/D battery
    python scripts/calibrate_decoder.py --from-battery <dir> \
        --population data/processed/decoder_population_candidates.json

``--population`` (Revision 2.2, docs/DECISIONS.md D4): screens a FROZEN
candidate file instead of the descending neurons. The file must carry
``left_candidates`` / ``right_candidates`` node-index lists (L/R side rule and
cross-seed consistency were already enforced when it was frozen, before any
screen); the §22 qualifying rule and §23 freeze below are unchanged and the
§21 DNa02-first check is recorded as overridden. The battery must have
recorded the candidates as an extra ``x_*`` group (``--extra-groups``); when
a fresh battery is requested, it is added automatically.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from flypong import config as _config
from flypong.brain.decoder import SteeringDecoder

# Frozen thresholds — identical to calibrate_vision.py's §19 operationalization.
GO_MIN_DIFF_HZ = 0.5
GO_MIN_DNS = 10
ACTIVITY_FLOOR_HZ = 0.5

PROCESSED_DIR = _config.repo_root() / "data" / "processed"
CALIBRATION_DIR = _config.repo_root() / "data" / "calibration"

HELD_LABELS = {"center": "B_centered", "left": "C_side1_held", "right": "D_side2_held"}


# ---------------------------------------------------------------------------
# battery loading (shared with calibrate_vision.py artifacts)
# ---------------------------------------------------------------------------


def load_population(path: str | Path) -> dict:
    """Load a frozen ``--population`` candidate file (Revision 2.2).

    Returns a dict with ``ids`` (sorted unique node indices), ``sides``
    (L/R per id), ``body_ids`` per id, and provenance fields. The file's
    L/R membership IS the side assignment — frozen before any screen.
    """
    path = Path(path)
    data = json.loads(path.read_text())
    for key in ("left_candidates", "right_candidates"):
        if key not in data:
            raise SystemExit(f"population file {path} lacks {key!r}")
    left = sorted({int(x) for x in data["left_candidates"]})
    right = sorted({int(x) for x in data["right_candidates"]})
    overlap = set(left) & set(right)
    if overlap:
        raise SystemExit(f"population file {path} has ids in both sides: {sorted(overlap)}")
    ids = np.array(sorted(set(left) | set(right)), dtype=np.int64)
    side_of = {n: "L" for n in left}
    side_of.update({n: "R" for n in right})
    body_of = {}
    members = data.get("members") or []
    for m in members:
        try:
            body_of[int(m["node_index"])] = int(m["body_id"])
        except (KeyError, TypeError, ValueError):
            pass
    return {
        "path": str(path),
        "name": str(data.get("name", path.stem)),
        "ids": ids,
        "sides": np.array([side_of[int(n)] for n in ids], dtype=object),
        "body_ids": np.array([body_of.get(int(n), 0) for n in ids], dtype=np.uint64),
        "definition": data.get("definition", {}),
    }


def _find_population_group(battery_dir: Path, pop_ids: np.ndarray) -> tuple[str, np.ndarray]:
    """Find the battery's recorded extra group containing ALL population ids.

    Batteries record extra groups as ``x_<name>`` arrays (node indices) in
    groups.npz, with matching per-tick ``x_<name>`` columns in every trial
    npz (scripts/calibrate_vision.py --extra-groups).
    """
    with np.load(battery_dir / "groups.npz", allow_pickle=False) as g:
        for name in sorted(g.files):
            if not name.startswith("x_"):
                continue
            idx = np.asarray(g[name], dtype=np.int64)
            if np.isin(pop_ids, idx).all():
                return name, idx
    raise SystemExit(
        f"battery {battery_dir} does not record the frozen population as an "
        "extra group — re-run the battery with --extra-groups (see "
        "scripts/calibrate_decoder.py --population)"
    )


def _load_battery(
    battery_dir: Path, population: dict | None = None
) -> tuple[dict, dict, np.ndarray, np.ndarray, np.ndarray]:
    """Load groups + per-(label, seed) plateau rate arrays from a battery.

    Default records the descending neurons (``dn`` group). With
    ``population``, records the frozen candidates' columns from the extra
    ``x_<group>`` arrays instead (same plateau definition: last 50%).
    """
    manifest = json.loads((battery_dir / "battery_manifest.json").read_text())
    g = np.load(battery_dir / "groups.npz", allow_pickle=False)
    if population is None:
        ids = g["dn"]
        sides = np.asarray(g["dn_sides"], dtype=object)
        body_ids = g["dn_body_ids"]
        counts_key = "dn"
    else:
        group_name, group_idx = _find_population_group(battery_dir, population["ids"])
        pos = {int(n): i for i, n in enumerate(group_idx)}
        cols = np.array([pos[int(n)] for n in population["ids"]], dtype=np.int64)
        ids = population["ids"]
        sides = population["sides"]
        body_ids = population["body_ids"]
        counts_key = group_name
        g.close()

    trials: dict[str, dict[int, dict]] = {}
    for p in sorted(battery_dir.glob("trial_*_s*.npz")):
        stem = p.stem[len("trial_"):]
        label, seed_str = stem.rsplit("_s", 1)
        data = np.load(p, allow_pickle=False)
        n = int(data["n_ticks"])
        tick = float(data["tick_ms"])
        pl = slice(n // 2, n)  # last 50% (matches calibrate_vision._plateau_slices)
        counts = data[counts_key]
        rates = (counts[pl].sum(axis=0) / ((pl.stop - pl.start) * tick / 1000.0))
        if population is not None:
            rates = rates[cols]
        trials.setdefault(label, {})[int(seed_str)] = {"plateau_dn_hz": rates}
    return manifest, trials, np.asarray(ids), np.asarray(body_ids), sides


# ---------------------------------------------------------------------------
# §21 DNa02-first check / §22 screen / §23 freeze
# ---------------------------------------------------------------------------


def _signed_pop(rates: np.ndarray, right_idx: np.ndarray, left_idx: np.ndarray) -> float:
    if right_idx.size == 0 or left_idx.size == 0:
        return 0.0
    return float(rates[right_idx].mean() - rates[left_idx].mean())


def _cross_seed_null(trials: dict, label: str, dn: np.ndarray) -> np.ndarray | None:
    reps = trials.get(label) or {}
    seeds = sorted(reps)
    if len(seeds) < 2:
        return None
    return reps[seeds[1]]["plateau_dn_hz"] - reps[seeds[0]]["plateau_dn_hz"]


def _dna02_check(trials: dict, dn: np.ndarray, body_ids: np.ndarray) -> dict:
    """The §21 DNa02-first rule (descending readout path only)."""
    meta = pl.read_parquet(PROCESSED_DIR / "neuron_metadata.parquet")
    dna02 = meta.filter(pl.col("type") == "DNa02")
    report: dict = {"checked": True, "found": int(dna02.height)}
    dna02_pair = {}
    for row in dna02.iter_rows(named=True):
        node = int(row["node_index"])
        pos = np.flatnonzero(dn == node)
        if pos.size:
            dna02_pair[str(row["side"])] = int(pos[0])
    if {"L", "R"} <= set(dna02_pair):
        seeds = sorted(trials[HELD_LABELS["left"]])
        left_t = trials[HELD_LABELS["left"]]
        right_t = trials[HELD_LABELS["right"]]
        i_r, i_l = dna02_pair["R"], dna02_pair["L"]
        per_seed = {}
        for s in seeds:
            sp_l = _signed_pop(left_t[s]["plateau_dn_hz"], np.array([i_r]), np.array([i_l]))
            sp_r = _signed_pop(right_t[s]["plateau_dn_hz"], np.array([i_r]), np.array([i_l]))
            per_seed[str(s)] = {"signed_left_target_hz": sp_l, "signed_right_target_hz": sp_r}
        lat = float(np.mean([v["signed_right_target_hz"] - v["signed_left_target_hz"]
                             for v in per_seed.values()]))
        lat_sign_consistent = all(
            (v["signed_right_target_hz"] - v["signed_left_target_hz"]) > 0
            for v in per_seed.values()
        )
        null_r = _cross_seed_null(trials, HELD_LABELS["right"], dn)
        null_l = _cross_seed_null(trials, HELD_LABELS["left"], dn)
        pair_null = float(np.abs(null_r[[i_r]] - null_l[[i_l]]).mean()) if null_r is not None and null_l is not None else None
        act = min(
            min(float(np.mean([left_t[s]["plateau_dn_hz"][i_r] for s in seeds])),
                float(np.mean([right_t[s]["plateau_dn_hz"][i_r] for s in seeds]))),
            min(float(np.mean([left_t[s]["plateau_dn_hz"][i_l] for s in seeds])),
                float(np.mean([right_t[s]["plateau_dn_hz"][i_l] for s in seeds]))),
        )
        report.update({
            "pair": {"R_node_index": int(dn[i_r]), "L_node_index": int(dn[i_l]),
                     "R_body_id": int(body_ids[i_r]), "L_body_id": int(body_ids[i_l])},
            "per_seed_signed_hz": per_seed,
            "lateralization_score_hz": lat,
            "sign_consistent_across_seeds": bool(lat_sign_consistent),
            "pair_cross_seed_null_hz": pair_null,
            "min_side_mean_rate_hz": act,
            "usable": bool(
                lat_sign_consistent
                and abs(lat) >= GO_MIN_DIFF_HZ
                and (pair_null is None or abs(lat) > pair_null)
                and act >= ACTIVITY_FLOOR_HZ
            ),
        })
    else:
        report["usable"] = False
        report["reason"] = "bilateral DNa02 pair not found among recorded DNs"
    return report


def calibrate_from_battery(
    battery_dir: Path, smoothing_tau_ms: float, population: dict | None = None
) -> dict:
    """Run the §21/§22 screen on a vision battery; returns the full report.

    ``population`` (Revision 2.2) restricts the §22 screen to a frozen
    candidate file (visual-pathway readout, docs/DECISIONS.md D4) and
    overrides the §21 DNa02-first check.
    """
    manifest, trials, dn, body_ids, sides = _load_battery(battery_dir, population)
    for need in HELD_LABELS.values():
        if need not in trials or not trials[need]:
            raise SystemExit(f"battery {battery_dir} lacks trial {need} — "
                             "run with --trials B,C,D")

    seeds = sorted(trials[HELD_LABELS["left"]])
    rates = {s: trials[s] for s in HELD_LABELS.values()}
    left_t = rates[HELD_LABELS["left"]]
    right_t = rates[HELD_LABELS["right"]]
    center_t = rates[HELD_LABELS["center"]]

    is_L = sides == "L"
    is_R = sides == "R"

    # ---- §21: DNa02 first (superseded under a --population override) -------
    if population is not None:
        dna02_report: dict = {
            "checked": False,
            "found": 0,
            "usable": False,
            "reason": (
                "--population override active (Revision 2.2 visual-pathway "
                "readout, docs/DECISIONS.md D1/D4): the §21 DNa02-first rule "
                "applies to the descending readout only"
            ),
        }
    else:
        dna02_report = _dna02_check(trials, dn, body_ids)

    # ---- §22 screen --------------------------------------------------------
    d_per_seed = {s: right_t[s]["plateau_dn_hz"] - left_t[s]["plateau_dn_hz"] for s in seeds}
    d_first = d_per_seed[seeds[0]]
    sign_consistent = np.ones(d_first.shape, dtype=bool)
    min_abs = np.abs(d_first).copy()
    for s in seeds[1:]:
        sign_consistent &= np.sign(d_per_seed[s]) == np.sign(d_first)
        min_abs = np.minimum(min_abs, np.abs(d_per_seed[s]))
    mean_rate_cd = np.mean(
        [0.5 * (left_t[s]["plateau_dn_hz"] + right_t[s]["plateau_dn_hz"]) for s in seeds],
        axis=0,
    )
    qualifying = (
        sign_consistent
        & (min_abs >= GO_MIN_DIFF_HZ)
        & (mean_rate_cd >= ACTIVITY_FLOOR_HZ)
        & np.isin(sides, ["L", "R"])
    )
    right_pop = qualifying & is_R & (d_first > 0)   # fires more under right target
    left_pop = qualifying & is_L & (d_first < 0)    # fires more under left target

    # ---- population signed activity per seed / §23 freeze ------------------
    sp = {}
    for name, reps in (("left_target", left_t), ("right_target", right_t), ("center", center_t)):
        sp[name] = {
            str(s): _signed_pop(reps[s]["plateau_dn_hz"], np.flatnonzero(right_pop), np.flatnonzero(left_pop))
            for s in seeds
        }
    swing_per_seed = {
        str(s): sp["right_target"][str(s)] - sp["left_target"][str(s)] for s in seeds
    }
    swing = float(np.mean(list(swing_per_seed.values())))
    center_bias = float(np.mean([v for v in sp["center"].values()]))
    response_scale = swing / 2.0

    pop_null = None
    for name in ("left_target", "right_target"):
        vals = sp[name]
        if len(vals) >= 2:
            ss = sorted(vals)
            n = abs(vals[ss[1]] - vals[ss[0]])
            pop_null = n if pop_null is None else max(pop_null, n)

    criteria = {
        "n_qualifying_ge_min": int(right_pop.sum() + left_pop.sum()) >= GO_MIN_DNS
        if (right_pop.sum() + left_pop.sum()) else False,
        "both_populations_non_empty": bool(right_pop.any() and left_pop.any()),
        "swing_sign_consistent_across_seeds": bool(
            all(v > 0 for v in swing_per_seed.values())
        ),
        "swing_ge_min_diff_hz": bool(swing >= GO_MIN_DIFF_HZ),
        "swing_exceeds_population_cross_seed_null": bool(
            pop_null is None or swing > pop_null
        ),
        "center_bias_below_swing": bool(abs(center_bias) < swing),
    }

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "battery_dir": str(battery_dir),
        "battery_manifest_config": manifest.get("config", {}),
        "population_override": (
            {
                "file": population["path"],
                "name": population["name"],
                "definition": population["definition"],
                "n_candidates": int(dn.size),
                "n_left_candidates": int((sides == "L").sum()),
                "n_right_candidates": int((sides == "R").sum()),
                "readout": (
                    "visual-pathway neurons (Revision 2.2, docs/DECISIONS.md)"
                ),
            }
            if population is not None
            else None
        ),
        "seeds_used": seeds,
        "criteria_thresholds": {
            "min_sustained_differential_hz": GO_MIN_DIFF_HZ,
            "min_descending_neurons": GO_MIN_DNS,
            "activity_floor_hz": ACTIVITY_FLOOR_HZ,
            "sign_consistency": "same d sign in every seed replicate",
        },
        "dna02_check": dna02_report,
        "screen": {
            "n_qualifying_total": int(right_pop.sum() + left_pop.sum()),
            "n_right_population": int(right_pop.sum()),
            "n_left_population": int(left_pop.sum()),
            "mean_abs_d_qualifying_hz": float(np.abs(d_first[qualifying]).mean())
            if qualifying.any() else 0.0,
        },
        "population_signed_hz": sp,
        "swing_per_seed_hz": swing_per_seed,
        "swing_hz": swing,
        "population_cross_seed_null_hz": pop_null,
        "center_bias_hz": center_bias,
        "response_scale_hz": response_scale,
        "smoothing_tau_ms": smoothing_tau_ms,
        "criteria": criteria,
        "decision": "GO" if all(criteria.values()) else "NO-GO",
        "_indices": {
            "right_population": np.flatnonzero(right_pop),
            "left_population": np.flatnonzero(left_pop),
            "qualifying": qualifying,
            "d_first": d_first,
            "dn": dn,
            "body_ids": body_ids,
            "sides": sides,
        },
    }


def _write_csv(path: Path, idx: dict) -> None:
    dn, body_ids, sides = idx["dn"], idx["body_ids"], idx["sides"]
    d = idx["d_first"]
    qual = idx["qualifying"]
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["body_id", "node_index", "side", "differential_hz_seed0",
                    "qualifying", "in_right_population", "in_left_population"])
        rpop = set(idx["right_population"].tolist())
        lpop = set(idx["left_population"].tolist())
        for i in range(dn.size):
            w.writerow([
                int(body_ids[i]), int(dn[i]), str(sides[i]), f"{d[i]:.4f}",
                bool(qual[i]), i in rpop, i in lpop,
            ])


def _freeze(
    report: dict, idx: dict, battery_dir: Path, smoothing_tau_ms: float
) -> tuple[Path, Path]:
    """Write decoder_neurons.json + config/decoder.yaml (GO path)."""
    pop = report.get("population_override")
    if pop is not None:
        selection_rule = (
            "Revision 2.2 visual-pathway readout (docs/DECISIONS.md D1/D4; "
            "PLAN §21 descending readout experimentally refuted): §22 screen "
            "on the FROZEN candidate population "
            f"{pop['name']} ({pop['file']}, {pop['n_left_candidates']} left / "
            f"{pop['n_right_candidates']} right candidates), restricted to "
            "sign-consistent-across-seeds |plateau d| >= "
            f"{GO_MIN_DIFF_HZ} Hz neurons with mean C/D rate >= "
            f"{ACTIVITY_FLOOR_HZ} Hz; sign carried by membership "
            "(right_population: d>0, left_population: d<0). Candidates were "
            "frozen from calibration data BEFORE the screen; FROZEN per "
            "PLAN §54 — never reselected from Pong outcomes."
        )
    else:
        selection_rule = (
            "PLAN §21-§23 screen (scripts/calibrate_decoder.py): DNa02 "
            "checked first; otherwise sign-consistent-across-seeds "
            f"|plateau d| >= {GO_MIN_DIFF_HZ} Hz descending neurons with mean "
            f"C/D rate >= {ACTIVITY_FLOOR_HZ} Hz; sign carried by membership "
            "(right_population: d>0, left_population: d<0). FROZEN per "
            "PLAN §54 — never reselected from Pong outcomes."
        )
    payload = {
        "left_population": [int(idx["dn"][i]) for i in idx["left_population"]],
        "right_population": [int(idx["dn"][i]) for i in idx["right_population"]],
        "center_bias": report["center_bias_hz"],
        "response_scale": report["response_scale_hz"],
        "smoothing_tau_ms": smoothing_tau_ms,
        "metadata": {
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "source_battery": str(battery_dir),
            "selection_rule": selection_rule,
            "population_override": pop,
            "dna02_usable": report["dna02_check"].get("usable"),
            "n_right_population": report["screen"]["n_right_population"],
            "n_left_population": report["screen"]["n_left_population"],
            "population_body_ids": {
                "right_population": [int(idx["body_ids"][i]) for i in idx["right_population"]],
                "left_population": [int(idx["body_ids"][i]) for i in idx["left_population"]],
            },
        },
    }

    # Prepare BOTH artifacts in memory before writing anything, so a comment
    # mismatch in config/decoder.yaml cannot leave a half-frozen state.
    cfg_path = _config.repo_root() / "config" / "decoder.yaml"
    text = cfg_path.read_text()
    text = text.replace(
        "center_bias: null          # filled by calibration (Stage 6)",
        f"center_bias: {payload['center_bias']:.6f}      # FROZEN Stage 6 (PLAN §22/§23)",
    )
    text = text.replace(
        "response_scale: null       # filled by calibration (Stage 6)",
        f"response_scale: {payload['response_scale']:.6f}     # FROZEN Stage 6 (PLAN §22/§23)",
    )
    if "center_bias: null" in text or "response_scale: null" in text:
        raise SystemExit("config/decoder.yaml still contains null placeholders; "
                         "expected exact comment lines were not found")

    dec_path = PROCESSED_DIR / "decoder_neurons.json"
    dec_path.write_text(json.dumps(payload, indent=2) + "\n")
    cfg_path.write_text(text)
    return dec_path, cfg_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="calibrate_decoder.py",
        description="Screen bilateral descending candidates and freeze the decoder (Stage 6).",
    )
    parser.add_argument("--from-battery", default=None, metavar="DIR",
                        help="reuse an existing vision battery directory "
                             "(its B/C/D trials are the §22 left/center/right targets)")
    parser.add_argument("--population", default=None, metavar="JSON",
                        help="frozen candidate file (left_candidates / "
                             "right_candidates node indices; Revision 2.2 "
                             "visual-pathway readout) screened instead of the "
                             "descending neurons; the battery must record it "
                             "as an extra group (added automatically for a "
                             "fresh battery)")
    parser.add_argument("--hold-ticks", type=int, default=600,
                        help="held-stimulus ticks for a fresh battery (default 600)")
    parser.add_argument("--polarity", default="dark_on_background")
    parser.add_argument("--background-drive", type=float, default=4.0)
    parser.add_argument("--contrast-gain", type=float, default=4.0)
    parser.add_argument("--background-rate-hz", type=float, default=150.0)
    parser.add_argument("--background-gain", type=float, default=4.0)
    parser.add_argument("--label", default=None, help="fresh-battery iteration tag")
    parser.add_argument("--no-write", action="store_true",
                        help="report only; do not write decoder_neurons.json / config")
    args = parser.parse_args(argv)

    smoothing_tau_ms = float(_config.load_yaml("decoder")["smoothing_ms"])

    population = load_population(args.population) if args.population else None

    if args.from_battery:
        battery_dir = Path(args.from_battery)
    else:
        # Fresh battery: same machinery/policy as scripts/calibrate_vision.py.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import calibrate_vision as cv

        extra_args = []
        if population is not None:
            # Record the frozen candidates as an extra per-tick group so the
            # screen can read their plateau rates from the battery npz files.
            group_npz = CALIBRATION_DIR / f"population_{population['name']}.npz"
            np.savez_compressed(group_npz, readout=population["ids"].astype(np.int64))
            extra_args = ["--extra-groups", str(group_npz)]

        rc = cv.main([
            "--trials", "B,C,D",
            "--hold-ticks", str(args.hold_ticks),
            "--polarity", args.polarity,
            "--background-drive", str(args.background_drive),
            "--contrast-gain", str(args.contrast_gain),
            "--background-rate-hz", str(args.background_rate_hz),
            "--background-gain", str(args.background_gain),
            "--label", args.label or "decoder_battery",
            *extra_args,
        ])
        if rc != 0:
            return rc
        dirs = sorted(CALIBRATION_DIR.glob(f"vision_battery_*_{args.label or 'decoder_battery'}"))
        battery_dir = dirs[-1]

    report = calibrate_from_battery(battery_dir, smoothing_tau_ms, population)
    idx = report.pop("_indices")

    out_dir = CALIBRATION_DIR / f"decoder_calibration_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "decoder_calibration_report.json").write_text(json.dumps(report, indent=2) + "\n")
    _write_csv(out_dir / "decoder_candidates.csv", idx)

    print(f"\nbattery: {battery_dir}")
    if report["population_override"] is not None:
        pop = report["population_override"]
        print(f"population: {pop['name']} ({pop['n_left_candidates']} L / "
              f"{pop['n_right_candidates']} R candidates) — visual-pathway "
              "readout (Revision 2.2)")
    print(f"decision: {report['decision']}")
    print(f"  n right/left population: {report['screen']['n_right_population']}"
          f" / {report['screen']['n_left_population']}")
    print(f"  swing {report['swing_hz']:+.4f} Hz | center bias {report['center_bias_hz']:+.4f} Hz"
          f" | response scale {report['response_scale_hz']:.4f} Hz"
          f" | pop cross-seed null {report['population_cross_seed_null_hz']}")
    print(f"  criteria: {report['criteria']}")
    print(f"report: {out_dir / 'decoder_calibration_report.json'}")

    if report["decision"] != "GO" or args.no_write:
        print("not freezing (decision != GO or --no-write)")
        return 0 if report["decision"] == "GO" else 1

    dec_path, cfg_path = _freeze(report, idx, battery_dir, smoothing_tau_ms)
    # Round-trip validation through the real loader.
    dec = SteeringDecoder.from_config(PROCESSED_DIR)
    print(f"frozen: {dec_path}")
    print(f"frozen: {cfg_path} (center_bias={dec.center_bias:.6f}, "
          f"response_scale={dec.response_scale:.6f}, tau={dec.smoothing_tau_ms} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
