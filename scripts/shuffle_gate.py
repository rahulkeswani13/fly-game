#!/usr/bin/env python
"""Sign-shuffle control gate for a calibration battery directory.

Methodology (frozen; learned from the iteration-2/3 false-positive lesson):
the scripted §19 probe gate alone produces chance-level "qualifying" DNs, so
every probe/GO reading is gated with a SIGN-SHUFFLE CONTROL computed on the
battery's own per-DN plateau differentials:

  * SIGN-FLIP control (per-neuron carriers): for the side-assigned
    descending neurons, d_i^(s) = plateau rate(D: right target) -
    rate(C: left target) per seed. A neuron is a candidate iff |d| >= 0.5 Hz
    in EVERY seed ("both-above") and a CARRIER iff additionally the
    differential sign is the same in every seed. The control flips each
    neuron's cross-seed pairing at random (equivalent to swapping that
    neuron's left/right target labels), which preserves the both-above set
    exactly; under the null the carrier count is Binomial(n_both, 0.5).
    Observed carriers must sit above the 99th percentile of the null.
  * SIDE-LABEL control (population lateralization): lateralization score
    T = mean(d | side R) - mean(d | side L) with d seed-averaged; the control
    permutes the L/R side labels across side-assigned neurons and reports the
    two-sided permutation p-value and z-score. T must exceed its null.
  * Cross-seed same-stimulus nulls (mean |rate(C,s2) - rate(C,s1)| and the
    same for D) are reported as the noise scale.
  * Cross-seed correlation of the per-neuron differentials over active
    neurons (>= 0.5 Hz mean plateau rate) — the reproducibility metric.

Only visual-battery data is touched (no Pong outcomes anywhere; PLAN §54).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DEFAULT_SEEDS = (1042, 2042)
THR_HZ = 0.5
N_PERM = 2000


def _plateau_rate(arr: np.ndarray, tick_ms: float) -> np.ndarray:
    n = arr.shape[0]
    return arr[n // 2:].sum(axis=0) / ((n - n // 2) * tick_ms / 1000.0)


def analyze(battery_dir: Path, seeds: tuple[int, ...] = DEFAULT_SEEDS) -> dict:
    groups = np.load(battery_dir / "groups.npz", allow_pickle=False)
    dn = groups["dn"]
    sides = np.asarray(groups["dn_sides"], dtype=object)

    def rate(label: str, seed: int) -> np.ndarray:
        z = np.load(battery_dir / f"trial_{label}_s{seed}.npz", allow_pickle=False)
        return _plateau_rate(z["dn"], float(z["tick_ms"]))

    have = all(
        (battery_dir / f"trial_{lab}_s{s}.npz").is_file()
        for lab in ("C_side1_held", "D_side2_held")
        for s in seeds
    )
    if not have:
        return {"error": "battery lacks C/D trials for seeds", "seeds": list(seeds)}

    r_c = {s: rate("C_side1_held", s) for s in seeds}
    r_d = {s: rate("D_side2_held", s) for s in seeds}
    d = {s: r_d[s] - r_c[s] for s in seeds}
    d_first = d[seeds[0]]

    is_lr = np.isin(sides, ["L", "R"])
    mean_rate = 0.5 * (r_c[seeds[0]] + r_d[seeds[0]])
    act = mean_rate >= THR_HZ

    # scripted-style qualifying set (selection is reported, not gated on)
    sign_consistent = np.ones(d_first.shape, dtype=bool)
    min_abs = np.abs(d_first).copy()
    for s in seeds[1:]:
        sign_consistent &= np.sign(d[s]) == np.sign(d_first)
        min_abs = np.minimum(min_abs, np.abs(d[s]))
    qualifying = is_lr & sign_consistent & (min_abs >= THR_HZ)
    n_qual = int(qualifying.sum())

    # both-above (candidates) and carriers (sign-consistent candidates)
    both = is_lr.copy()
    for s in seeds:
        both &= np.abs(d[s]) >= THR_HZ
    n_both = int(both.sum())
    n_carr = int((both & sign_consistent).sum())

    # SIGN-FLIP control: flips preserve the both-above set exactly; under the
    # null, carrier count ~ Binomial(n_both, 0.5). For >2 seeds the observed
    # consistency (same sign across all seeds) is compared against the
    # simulated flip null per seed.
    rng = np.random.default_rng(20260913)
    if n_both:
        p_flip_one = 0.5 ** (len(seeds) - 1)
        null = rng.binomial(n_both, p_flip_one, size=N_PERM)
        p_flip = float(((null >= n_carr).sum() + 1) / (N_PERM + 1))
        flip_null_p99 = float(np.quantile(null, 0.99))
    else:
        p_flip, flip_null_p99 = float("nan"), float("nan")

    # SIDE-LABEL control on the population lateralization (seed-averaged d).
    dbar = np.mean([d[s] for s in seeds], axis=0)
    lr_idx = np.flatnonzero(is_lr)
    rmask = sides[lr_idx] == "R"
    n_r, n_l = int(rmask.sum()), int((~rmask).sum())
    lat = float("nan")
    p_lat = float("nan")
    lat_z = float("nan")
    if n_r and n_l:
        vals = dbar[lr_idx]
        lat = float(vals[rmask].mean() - vals[~rmask].mean())
        null_t = np.empty(N_PERM)
        for k in range(N_PERM):
            pm = rng.permutation(vals.size)
            null_t[k] = vals[pm[:n_r]].mean() - vals[pm[n_r:n_r + n_l]].mean()
        p_lat = float(((np.abs(null_t) >= abs(lat)).sum() + 1) / (N_PERM + 1))
        lat_z = float((lat - null_t.mean()) / null_t.std())

    # cross-seed same-stimulus nulls + differential correlation
    null_c = r_c[seeds[1]] - r_c[seeds[0]]
    null_d = r_d[seeds[1]] - r_d[seeds[0]]
    if act.sum() > 2 and d[seeds[0]][act].std() > 0 and d[seeds[1]][act].std() > 0:
        corr = float(np.corrcoef(d[seeds[0]][act], d[seeds[1]][act])[0, 1])
    else:
        corr = float("nan")

    # signed population activity per seed (right minus left side means)
    signed_pop = {}
    for name, rr in (("left_target", r_c), ("right_target", r_d)):
        per = {}
        for s in seeds:
            per[str(s)] = float(rr[s][sides == "R"].mean() - rr[s][sides == "L"].mean())
        signed_pop[name] = per
    swing = float(
        np.mean([v for v in signed_pop["right_target"].values()])
        - np.mean([v for v in signed_pop["left_target"].values()])
    )
    pop_cross_seed_null = float(max(
        abs(signed_pop["left_target"][str(seeds[1])] - signed_pop["left_target"][str(seeds[0])]),
        abs(signed_pop["right_target"][str(seeds[1])] - signed_pop["right_target"][str(seeds[0])]),
    )) if len(seeds) >= 2 else float("nan")

    return {
        "battery_dir": str(battery_dir),
        "seeds": [int(s) for s in seeds],
        "n_dn_recorded": int(dn.size),
        "n_side_assigned": int(is_lr.sum()),
        "n_active_ge_0p5hz": int(act.sum()),
        "n_qualifying_scripted": n_qual,
        "sign_shuffle_control": {
            "method": (
                "permutation of each neuron's cross-seed pairing (= swapping "
                "its left/right target labels); preserves the both-above set; "
                "null Binomial(n_both, 0.5^(seeds-1))"
            ),
            "n_both_above": n_both,
            "n_carriers_observed": n_carr,
            "flip_null_p99": flip_null_p99,
            "p_value": p_flip,
            "above_null": bool(np.isfinite(p_flip) and n_carr > flip_null_p99),
        },
        "lateralization_shuffle": {
            "lateralization_score_hz": lat,
            "z": lat_z,
            "p_value": p_lat,
            "above_null": bool(np.isfinite(p_lat) and p_lat < 0.01),
        },
        "cross_seed_null": {
            "mean_abs_null_left_target_hz": float(np.abs(null_c).mean()),
            "mean_abs_null_right_target_hz": float(np.abs(null_d).mean()),
            "mean_abs_signal_hz": float(np.abs(d_first).mean()),
            "differential_cross_seed_corr_active": corr,
        },
        "signed_pop_per_seed_hz": signed_pop,
        "swing_hz": swing,
        "population_cross_seed_null_hz": pop_cross_seed_null,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shuffle_gate.py")
    parser.add_argument("battery", metavar="DIR")
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--save", default=None, help="optional output JSON path")
    args = parser.parse_args(argv)
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    result = analyze(Path(args.battery), seeds)
    text = json.dumps(result, indent=2) + "\n"
    if args.save:
        Path(args.save).write_text(text)
    print(text)
    gate = result.get("sign_shuffle_control", {})
    lat = result.get("lateralization_shuffle", {})
    print(
        f"GATE: carriers {gate.get('n_carriers_observed')}/{gate.get('n_both_above')}"
        f" (null p99 {gate.get('flip_null_p99')}, p={gate.get('p_value')}) | "
        f"lat {lat.get('lateralization_score_hz')} Hz "
        f"(p={lat.get('p_value')}) | "
        f"corr {result.get('cross_seed_null', {}).get('differential_cross_seed_corr_active')}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
