#!/usr/bin/env python
"""Run the fixed visual calibration battery and analyze it (Stage 5; PLAN §19).

Stimulus battery A-H (schedules from flypong/vision/calibration.py):

    A black field (target absent)          B centered target, held 3 s
    C target far side 1 (e=-1), held 3 s   D target far side 2 (e=+1), held 3 s
    E sweep side 1 -> side 2               F sweep side 2 -> side 1
    G held target with mid-recording reversal
    H onset/offset control

Per trial: a FRESH Retina and a FRESH BrainState (frozen reset policy —
trials are independent, PLAN §37 analog), advanced in 20 ms outer ticks with
``drive = retina.encode(error, dt_ms=20)`` (the (indices, values) sparse
drive). Recorded per tick: total spikes, per-neuron spike counts for
(a) all R1-R6 photoreceptors, (b) a fixed 512-neuron optic-lobe sample,
(c) ALL descending neurons (``superclass == 'descending_neuron'``), plus a
diagnostic group of every direct postsynaptic target of the photoreceptors.

The question (PLAN §19): does target location produce reproducible,
SUSTAINED downstream differences?  GO criterion (operationalized, frozen):

    >= 10 side-assigned descending neurons with sustained
    |rate(right target) - rate(left target)| >= 0.5 Hz over the last 50% of
    the hold (plateau), sign-consistent across the plateau split halves
    (>= 90%), and NOT transient-driven: median per-neuron
    |plateau| / |onset(200 ms)| differential >= 0.2.

All tuning of I_bg / contrast / Poisson background happens ONLY against this
battery's criteria (mean network rate in a sane band, no runaway, position
tuning) — never against Pong outcomes (PLAN §18, §54).

Usage:
    python scripts/calibrate_vision.py                    # full battery
    python scripts/calibrate_vision.py --trials A,B       # subset (probes)
    python scripts/calibrate_vision.py --polarity dark_on_background \
        --background-drive 4.0 --contrast-gain 4.0 \
        --background-rate-hz 150 --background-gain 4
    python scripts/calibrate_vision.py --trials B,C,D --hold-ticks 600     # iter-3
    python scripts/calibrate_vision.py --report-only <battery_dir>

Every trial runs once per brain seed (BRAIN_SEEDS = independent Poisson
realizations; default 1042 and 2042) and is saved as
trial_<label>_s<seed>.npz; the GO criterion requires sign-consistent
sustained differentials across every seed replicate.

Outputs under data/calibration/vision_battery_<timestamp>_<label>/ (gitignored):
    groups.npz, trial_<label>_s<seed>.npz (one per trial x seed),
    battery_manifest.json, calibration_report.json, dn_differential.csv.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from flypong import config as _config
from flypong.brain.state import BrainState
from flypong.connectome.graph import ConnectomeGraph
from flypong.vision.calibration import TICK_MS, calibration_battery
from flypong.vision.retina import Retina

# --- frozen experiment policy (documented in battery_manifest.json) ---------

BRAIN_SEED = 1042          # PLAN §39 example brain_a_seed; one brain (§ Stage 5 budget)
OPTIC_SAMPLE_SEED = 20260912   # optic-lobe sample draw (frozen; sorted node_index)
OPTIC_SAMPLE_N = 512
#: Brain seeds for replicate trials. Iteration-2 evidence (seed-paired C/D runs
#: produced a false-positive GO: corr(d_run1, d_run2) ~ 0 across seeds, null
#: same-stimulus differential 1.2 Hz >> signal 0.1 Hz) requires INDEPENDENT
#: Poisson realizations per trial and replicate-based sign consistency.
BRAIN_SEEDS = (1042, 2042)
#: Default held-stimulus length (ticks). 150 ticks = 3 s (the §19 battery
#: default, "held >= 2 s"). Overridable per run via --hold-ticks: iteration-2
#: diagnosis showed per-DN plateau rate noise ~1.2 Hz at a 1.5 s plateau, so
#: longer holds are the shot-noise lever (PLAN §19/§55 calibration lever only;
#: recorded in the battery manifest).
N_HOLD_TICKS = 150
#: MaleCNS v1.0 metadata has no 'optic' string in class/subclass/superclass;
#: the optic-lobe population is operationalized as the three visual
#: superclasses (measured: 99,167 neurons). Documented §19 deviation.
VISUAL_SUPERCLASSES = ("ol_intrinsic", "visual_projection", "visual_centrifugal")

ONSET_TICKS = 10           # "first 200 ms after onset" window (§19 GO criterion)
HELD_LABELS = ("B_centered", "C_side1_held", "D_side2_held")
SIDE_TARGET_TRIALS = {"C_side1_held": -1.0, "D_side2_held": +1.0}

PROCESSED_DIR = _config.repo_root() / "data" / "processed"
CALIBRATION_DIR = _config.repo_root() / "data" / "calibration"

# GO criterion thresholds (operationalization of PLAN §19 — frozen).
GO_MIN_DNS = 10
GO_MIN_DIFF_HZ = 0.5
GO_MIN_SPLIT_CONSISTENCY = 0.90
GO_MIN_SUSTAINED_FRACTION = 0.20
SPLIT_NEUTRAL_HZ = 0.25    # near-zero tolerance for split-half sign agreement

# Network sanity band (calibration criterion; §52-D "baseline tonic input").
NETWORK_RATE_BAND_HZ = (1.0, 5.0)
RUNAWAY_FACTOR = 2.0       # last-quarter rate must not exceed this x first-quarter


# ---------------------------------------------------------------------------
# recording groups
# ---------------------------------------------------------------------------


class Groups:
    """Fixed neuron groups recorded by the battery (frozen by seed/rule)."""

    def __init__(self, meta: pl.DataFrame, graph: ConnectomeGraph):
        self.meta = meta
        n = meta.height

        types = np.asarray(meta["type"].to_list(), dtype=object)
        superclass = np.asarray(meta["superclass"].to_list(), dtype=object)
        self.r1r6 = np.flatnonzero(types == "R1-R6").astype(np.int64)

        pool = np.flatnonzero(np.isin(superclass, VISUAL_SUPERCLASSES)).astype(np.int64)
        pool = np.sort(pool)
        rng = np.random.default_rng(OPTIC_SAMPLE_SEED)
        self.optic = np.sort(
            rng.choice(pool, size=min(OPTIC_SAMPLE_N, pool.size), replace=False)
        ).astype(np.int64)

        self.dn = np.flatnonzero(superclass == "descending_neuron").astype(np.int64)
        side = np.asarray(meta["side"].to_list(), dtype=object)
        self.dn_sides = side[self.dn]          # coalesce(somaSide, rootSide)
        self.dn_body_ids = (
            meta["body_id"].to_numpy().astype(np.uint64)[self.dn]
        )
        self.dn_left = self.dn[np.asarray(self.dn_sides == "L")]
        self.dn_right = self.dn[np.asarray(self.dn_sides == "R")]

        # Diagnostic group: every direct postsynaptic target of R1-R6.
        starts = graph.row_ptr[self.r1r6].astype(np.int64)
        ends = graph.row_ptr[self.r1r6 + 1].astype(np.int64)
        counts = ends - starts
        total = int(counts.sum())
        offsets = np.repeat(starts - (np.cumsum(counts) - counts), counts)
        edge_idx = offsets + np.arange(total, dtype=np.int64)
        self.lamina = np.unique(graph.dest[edge_idx]).astype(np.int64)

        self.r1r6_body_ids = meta["body_id"].to_numpy().astype(np.uint64)[self.r1r6]

    def summary(self) -> dict:
        sides = {s: int((self.dn_sides == s).sum()) for s in ("L", "R", "M", None)}
        return {
            "r1r6_input_layer": int(self.r1r6.size),
            "optic_sample": int(self.optic.size),
            "optic_pool_rule": (
                "no 'optic' string in MaleCNS v1.0 class/subclass/superclass; "
                "optic-lobe operationalized as visual superclasses "
                f"{VISUAL_SUPERCLASSES}; uniform draw, seed {OPTIC_SAMPLE_SEED}, "
                "then sorted by node_index"
            ),
            "descending_neurons": int(self.dn.size),
            "dn_side_counts": {str(k): v for k, v in sides.items()},
            "dn_with_side": int(sum(v for k, v in sides.items() if k in ("L", "R", "M"))),
            "lamina_targets_diagnostic": int(self.lamina.size),
        }

    def save(self, path: Path) -> None:
        extras = {
            f"x_{name}": idx for name, idx in _EXTRA_GROUPS.items()
        }
        np.savez_compressed(
            path,
            r1r6=self.r1r6,
            optic=self.optic,
            lamina=self.lamina,
            dn=self.dn,
            dn_sides=np.asarray(self.dn_sides, dtype=object).astype("U2"),
            dn_body_ids=self.dn_body_ids,
            r1r6_body_ids=self.r1r6_body_ids,
            optic_body_ids=self.meta["body_id"].to_numpy().astype(np.uint64)[self.optic],
            lamina_body_ids=self.meta["body_id"].to_numpy().astype(np.uint64)[self.lamina],
            **extras,
        )


# ---------------------------------------------------------------------------
# trial runner
# ---------------------------------------------------------------------------


def run_trial(
    schedule: dict,
    graph: ConnectomeGraph,
    brain_cfg,
    retina_cfg: dict,
    map_path: Path,
    seed: int = BRAIN_SEED,
) -> dict:
    """Run one battery trial; fresh Retina + fresh BrainState (frozen policy).

    ``seed`` seeds the trial's Poisson background RNG; different seeds are
    independent noise realizations (replicates), the same seed is bit-exact.
    """
    retina = Retina(map_path, vision_config=retina_cfg)
    brain = BrainState(graph, brain_cfg, seed=seed)
    errors = schedule["errors"]
    n_ticks = len(errors)
    tick_ms = float(schedule["tick_ms"])

    g = _CURRENT_GROUPS
    extras = _EXTRA_GROUPS
    arrays = {
        "r1r6": np.zeros((n_ticks, g.r1r6.size), dtype=np.uint8),
        "optic": np.zeros((n_ticks, g.optic.size), dtype=np.uint8),
        "lamina": np.zeros((n_ticks, g.lamina.size), dtype=np.uint8),
        "dn": np.zeros((n_ticks, g.dn.size), dtype=np.uint8),
        **{
            f"x_{name}": np.zeros((n_ticks, idx.size), dtype=np.uint8)
            for name, idx in extras.items()
        },
    }

    errors_arr = np.full(n_ticks, np.nan)
    total = np.zeros(n_ticks, dtype=np.int64)
    drive_sum = np.zeros(n_ticks, dtype=np.float64)
    t_wall0 = time.perf_counter()
    for i, err in enumerate(errors):
        idx, vals = retina.encode(err, dt_ms=tick_ms)
        errors_arr[i] = np.nan if err is None else float(err)
        counts = brain.advance(tick_ms, (idx, vals))
        total[i] = int(counts.sum())
        drive_sum[i] = float(vals.sum())
        for name, group in (
            ("r1r6", g.r1r6),
            ("optic", g.optic),
            ("lamina", g.lamina),
            ("dn", g.dn),
            *extras.items(),
        ):
            key = f"x_{name}" if name in extras else name
            c = counts[group]
            if c.max() > 255:  # pragma: no cover - refractory caps at 9/20 ms
                raise AssertionError("per-tick spike count exceeds uint8")
            arrays[key][i] = c.astype(np.uint8)
    wall_s = time.perf_counter() - t_wall0

    return {
        "label": schedule["label"],
        "errors": errors_arr,
        "total_spikes": total,
        "drive_sum": drive_sum,
        "arrays": arrays,
        "n_ticks": n_ticks,
        "tick_ms": tick_ms,
        "duration_s": n_ticks * tick_ms / 1000.0,
        "wall_s": wall_s,
        "brain_total_spikes": int(brain.total_spikes),
    }


# Set by main() before trials run (module-level so run_trial stays simple).
_CURRENT_GROUPS: Groups | None = None

# Optional probe groups (--extra-groups; default empty = behavior unchanged).
# Recorded per tick alongside the fixed groups and saved as ``x_<name>`` in
# the trial npz files and groups.npz. Used by the PLAN §52-D/§53 hop
# diagnostic (record 1-hop / 2-hop downstream sets of the strongest lamina
# signal carriers); never used by the standard battery.
_EXTRA_GROUPS: dict[str, np.ndarray] = {}


# ---------------------------------------------------------------------------
# analysis helpers
# ---------------------------------------------------------------------------


def _rate(counts: np.ndarray, window: slice, tick_ms: float) -> np.ndarray:
    """Per-neuron firing rate (Hz) over a tick window."""
    dur_s = (window.stop - window.start) * tick_ms / 1000.0
    if dur_s <= 0:
        raise ValueError("empty window")
    return counts[window].sum(axis=0) / dur_s


def _plateau_slices(n_ticks: int) -> tuple[slice, slice, slice]:
    """Last 50% of a hold window, split into two halves (sustained windows)."""
    start = n_ticks // 2
    mid = (start + n_ticks) // 2
    return slice(start, n_ticks), slice(start, mid), slice(mid, n_ticks)


def _pop_rate(rate: np.ndarray, idx: np.ndarray) -> float:
    return float(rate[idx].mean()) if idx.size else float("nan")


def _load_trial(out_dir: Path, label: str, seed: int) -> dict:
    data = np.load(out_dir / f"trial_{label}_s{seed}.npz", allow_pickle=False)
    arrays = {k: data[k] for k in ("r1r6", "optic", "lamina", "dn")}
    return {
        "label": label,
        "seed": seed,
        "errors": data["errors"],
        "total_spikes": data["total_spikes"],
        "drive_sum": data["drive_sum"],
        "arrays": arrays,
        "n_ticks": int(data["n_ticks"]),
        "tick_ms": float(data["tick_ms"]),
        "duration_s": float(data["duration_s"]),
        "wall_s": float(data["wall_s"]),
    }


def _load_replicates(out_dir: Path, label: str) -> dict:
    """All saved seed replicates of one trial label: {seed: trial_data}."""
    reps = {}
    for p in sorted(out_dir.glob(f"trial_{label}_s*.npz")):
        seed = int(p.stem.rsplit("_s", 1)[1])
        reps[seed] = _load_trial(out_dir, label, seed)
    return reps


def _trial_summary(tr: dict, groups: Groups, n_neurons: int) -> dict:
    """Compact per-trial numbers: mean rates over the whole trial + windows."""
    tick_ms = tr["tick_ms"]
    n_ticks = tr["n_ticks"]
    whole = slice(0, n_ticks)
    plateau, _, _ = _plateau_slices(n_ticks)
    first_q = slice(0, max(1, n_ticks // 4))
    last_q = slice(max(1, 3 * n_ticks // 4), n_ticks)

    net_rate = float(tr["total_spikes"][whole].sum()) / (n_neurons * tr["duration_s"])
    net_first = float(tr["total_spikes"][first_q].sum()) / (
        n_neurons * (first_q.stop - first_q.start) * tick_ms / 1000.0
    )
    net_last = float(tr["total_spikes"][last_q].sum()) / (
        n_neurons * (last_q.stop - last_q.start) * tick_ms / 1000.0
    )

    def _hz(arr, win):
        return float(_rate(arr, win, tick_ms).mean())

    dn_sides = np.asarray(groups.dn_sides, dtype=object)
    return {
        "label": tr["label"],
        "seed": tr.get("seed"),
        "duration_s": tr["duration_s"],
        "wall_s": tr["wall_s"],
        "total_spikes": int(tr["total_spikes"].sum()),
        "mean_network_hz": net_rate,
        "network_first_quarter_hz": net_first,
        "network_last_quarter_hz": net_last,
        "r1r6_hz_plateau": _hz(tr["arrays"]["r1r6"], plateau),
        "optic_hz_plateau": _hz(tr["arrays"]["optic"], plateau),
        "lamina_hz_plateau": _hz(tr["arrays"]["lamina"], plateau),
        "dn_hz_plateau": _hz(tr["arrays"]["dn"], plateau),
        "dn_left_hz_plateau": _hz(tr["arrays"]["dn"][:, dn_sides == "L"], plateau)
        if (dn_sides == "L").any()
        else float("nan"),
        "dn_right_hz_plateau": _hz(tr["arrays"]["dn"][:, dn_sides == "R"], plateau)
        if (dn_sides == "R").any()
        else float("nan"),
    }


# ---------------------------------------------------------------------------
# GO-criterion analysis (trials B/C/D) + E-H quantification
# ---------------------------------------------------------------------------


def _analyze_holds(trials: dict, groups: Groups) -> dict:
    """B/C/D analysis: lateralization, GO criterion, top-20 DNs.

    ``trials`` maps label -> {seed: trial_data}. The GO criterion is evaluated
    per seed replicate and requires sign-consistent, >= 0.5 Hz sustained
    differentials in EVERY replicate (independent Poisson realizations), plus
    split-half plateau consistency within each replicate. The same-stimulus
    cross-seed null differential is reported as the reproducibility control.
    """
    if not {"C_side1_held", "D_side2_held"} <= set(trials):
        return {"skipped": "trials C/D required"}

    seeds_c = sorted(trials["C_side1_held"])
    seeds_d = sorted(trials["D_side2_held"])
    seeds = sorted(set(seeds_c) & set(seeds_d))
    tick_ms = trials["C_side1_held"][seeds[0]]["tick_ms"]

    side_is_lr = np.isin(groups.dn_sides, ["L", "R"])
    sides = np.asarray(groups.dn_sides, dtype=object)

    def dn_rate(label: str, seed: int, win: slice) -> np.ndarray:
        return _rate(trials[label][seed]["arrays"]["dn"], win, tick_ms)

    out: dict = {}
    per_trial_rates = {}
    for label in ("A_black_field", "B_centered", "C_side1_held", "D_side2_held"):
        if label not in trials:
            continue
        for seed, tr in sorted(trials[label].items()):
            n_ticks = tr["n_ticks"]
            plateau, _, _ = _plateau_slices(n_ticks)
            onset = slice(0, min(ONSET_TICKS, n_ticks))
            r_plateau = _rate(tr["arrays"]["dn"], plateau, tick_ms)
            r_onset = _rate(tr["arrays"]["dn"], onset, tick_ms)
            per_trial_rates[f"{label}_s{seed}"] = {
                "plateau_dn_left_hz": float(r_plateau[sides == "L"].mean()),
                "plateau_dn_right_hz": float(r_plateau[sides == "R"].mean()),
                "plateau_dn_all_hz": float(r_plateau.mean()),
                "onset_dn_all_hz": float(r_onset.mean()),
            }
    out["per_trial_dn"] = per_trial_rates

    # Per-replicate differentials: d_i^(s) = rate(D, s) - rate(C, s).
    diffs = {}
    fracs = {}
    consistent_per_seed = {}
    for seed in seeds:
        n_c = trials["C_side1_held"][seed]["n_ticks"]
        n_d = trials["D_side2_held"][seed]["n_ticks"]
        pl_c, h1_c, h2_c = _plateau_slices(n_c)
        pl_d, h1_d, h2_d = _plateau_slices(n_d)
        d = dn_rate("D_side2_held", seed, pl_d) - dn_rate("C_side1_held", seed, pl_c)
        d_h1 = dn_rate("D_side2_held", seed, h1_d) - dn_rate("C_side1_held", seed, h1_c)
        d_h2 = dn_rate("D_side2_held", seed, h2_d) - dn_rate("C_side1_held", seed, h2_c)
        onset_c = slice(0, min(ONSET_TICKS, n_c))
        onset_d = slice(0, min(ONSET_TICKS, n_d))
        t_diff = dn_rate("D_side2_held", seed, onset_d) - dn_rate(
            "C_side1_held", seed, onset_c
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(np.abs(t_diff) < 1e-9, 1.0, np.abs(d) / np.abs(t_diff))
        consistent = (d_h1 * d_h2 > 0) | (
            np.minimum(np.abs(d_h1), np.abs(d_h2)) < SPLIT_NEUTRAL_HZ
        )
        diffs[seed] = d
        fracs[seed] = frac
        consistent_per_seed[seed] = consistent

    # Replicate-robust qualifying set: >= GO_MIN_DIFF_HZ and same sign in
    # every seed; split-half consistent in every seed.
    d_first = diffs[seeds[0]]
    qualifying = side_is_lr & (np.abs(d_first) >= GO_MIN_DIFF_HZ)
    for seed in seeds[1:]:
        qualifying &= np.abs(diffs[seed]) >= GO_MIN_DIFF_HZ
        qualifying &= np.sign(diffs[seed]) == np.sign(d_first)
    for seed in seeds:
        qualifying &= consistent_per_seed[seed]
    q_idx = np.flatnonzero(qualifying)

    # Same-stimulus null (reproducibility control): rate(C, s1) - rate(C, s2).
    null_stats = {}
    null_c = None
    if len(seeds_c) >= 2:
        s1, s2 = seeds_c[0], seeds_c[1]
        n_c1 = trials["C_side1_held"][s1]["n_ticks"]
        pl_c1, _, _ = _plateau_slices(n_c1)
        null = dn_rate("C_side1_held", s2, pl_c1) - dn_rate("C_side1_held", s1, pl_c1)
        null_c = null
        null_stats = {
            "definition": (
                "rate(C, seed s2) - rate(C, seed s1) over the same plateau — "
                "pure noise scale; the C-vs-D signal must exceed it to be real"
            ),
            "mean_abs_null_hz": float(np.abs(null).mean()),
            "std_null_hz": float(null.std()),
            "p_null_ge_0p5hz": float((np.abs(null) >= GO_MIN_DIFF_HZ).mean()),
            "mean_abs_signal_hz": float(np.abs(d_first).mean()),
            "p_signal_ge_0p5hz": float((np.abs(d_first) >= GO_MIN_DIFF_HZ).mean()),
            "signal_exceeds_null": bool(
                np.abs(d_first).mean() > np.abs(null).mean()
            ),
        }
        if seeds_d and len(seeds_d) >= 2:
            s1d, s2d = seeds_d[0], seeds_d[1]
            n_d1 = trials["D_side2_held"][s1d]["n_ticks"]
            pl_d1, _, _ = _plateau_slices(n_d1)
            null_d = dn_rate("D_side2_held", s2d, pl_d1) - dn_rate(
                "D_side2_held", s1d, pl_d1
            )
            null_stats["mean_abs_null_hz_right_target"] = float(np.abs(null_d).mean())

    # Population lateralization (§22), averaged over replicates; per-seed
    # values and the cross-seed same-stimulus population null are kept so the
    # lateralization score can be judged against its own noise scale.
    signed_pop_per_seed = {}
    signed_pop_c, signed_pop_d = [], []
    for seed in seeds:
        n_c = trials["C_side1_held"][seed]["n_ticks"]
        n_d = trials["D_side2_held"][seed]["n_ticks"]
        pl_c, _, _ = _plateau_slices(n_c)
        pl_d, _, _ = _plateau_slices(n_d)
        r_c = dn_rate("C_side1_held", seed, pl_c)
        r_d = dn_rate("D_side2_held", seed, pl_d)
        sp_c = float(r_c[sides == "R"].mean() - r_c[sides == "L"].mean())
        sp_d = float(r_d[sides == "R"].mean() - r_d[sides == "L"].mean())
        signed_pop_per_seed[str(seed)] = {
            "left_target_hz": sp_c,
            "right_target_hz": sp_d,
        }
        signed_pop_c.append(sp_c)
        signed_pop_d.append(sp_d)
    signed_pop_c = float(np.mean(signed_pop_c))
    signed_pop_d = float(np.mean(signed_pop_d))
    pop_null = None
    if len(seeds) >= 2:
        s1, s2 = seeds[0], seeds[1]
        per_seed = signed_pop_per_seed
        pop_null = {
            "definition": (
                "same-stimulus cross-seed difference of the population signed "
                "activity mean(DN_R) - mean(DN_L); the lateralization score "
                "must exceed this to be real"
            ),
            "abs_left_target_hz": abs(
                per_seed[str(s2)]["left_target_hz"] - per_seed[str(s1)]["left_target_hz"]
            ),
            "abs_right_target_hz": abs(
                per_seed[str(s2)]["right_target_hz"] - per_seed[str(s1)]["right_target_hz"]
            ),
        }

    median_frac = (
        float(np.median([np.median(fracs[s][q_idx]) for s in seeds]))
        if q_idx.size
        else float("nan")
    )
    n_q = int(q_idx.size)

    checks = {
        "n_qualifying_ge_10": n_q >= GO_MIN_DNS,
        "sign_consistent_across_replicates": n_q > 0,
        "split_half_sign_consistency_ge_090": bool(
            q_idx.size
            and all(
                consistent_per_seed[s][q_idx].mean() >= GO_MIN_SPLIT_CONSISTENCY
                for s in seeds
            )
        ),
        "median_sustained_fraction_ge_020": (
            bool(median_frac >= GO_MIN_SUSTAINED_FRACTION) if q_idx.size else False
        ),
        "signal_exceeds_seed_null": bool(
            null_stats.get("signal_exceeds_null", False)
        )
        if null_stats
        else None,
    }
    active = {k: v for k, v in checks.items() if v is not None}
    go_pass = all(active.values())

    order = np.argsort(-np.abs(d_first))[:20]
    top20 = [
        {
            "rank": r + 1,
            "body_id": int(groups.dn_body_ids[i]),
            "node_index": int(groups.dn[i]),
            "side": str(groups.dn_sides[i]),
            "rate_left_target_hz": float(diffs[seeds[0]][i] < 0 and 0.0 or 0.0),
            "differential_hz_per_seed": {
                str(s): float(diffs[s][i]) for s in seeds
            },
            "onset_differential_hz_seed0": None,
            "sustained_fraction_seed0": float(fracs[seeds[0]][i]),
        }
        for r, i in enumerate(order)
    ]
    # Fill the numeric per-DN fields properly (rates per seed).
    for entry in top20:
        i = entry["node_index"]
        i = int(np.flatnonzero(groups.dn == i)[0])
        per_seed_rates = {}
        for seed in seeds:
            n_c = trials["C_side1_held"][seed]["n_ticks"]
            n_d = trials["D_side2_held"][seed]["n_ticks"]
            pl_c, _, _ = _plateau_slices(n_c)
            pl_d, _, _ = _plateau_slices(n_d)
            per_seed_rates[str(seed)] = {
                "left_hz": float(dn_rate("C_side1_held", seed, pl_c)[i]),
                "right_hz": float(dn_rate("D_side2_held", seed, pl_d)[i]),
            }
        entry["rates_per_seed"] = per_seed_rates
        del entry["rate_left_target_hz"]
        del entry["onset_differential_hz_seed0"]

    out["lateralization"] = {
        "definition": (
            "per-DN signed_activity = rate(D: e=+1) - rate(C: e=-1), "
            "sustained = last 50% of the hold, per seed replicate; "
            "population signed_activity = mean(DN_R) - mean(DN_L); "
            "lateralization_score = signed_pop(right target) - signed_pop(left target)"
        ),
        "signed_pop_left_target_hz": signed_pop_c,
        "signed_pop_right_target_hz": signed_pop_d,
        "lateralization_score_hz": signed_pop_d - signed_pop_c,
        "max_abs_dn_differential_hz": (
            float(np.abs(d_first[side_is_lr]).max()) if side_is_lr.any() else 0.0
        ),
        "mean_abs_dn_differential_hz": float(np.abs(d_first).mean()),
        "n_dn_qualifying_side_assigned": n_q,
        "n_dn_qualifying_all": int(
            (
                (np.abs(d_first) >= GO_MIN_DIFF_HZ)
                & np.isin(groups.dn_sides, ["L", "R"])
            ).sum()
        ),
        "mean_abs_differential_qualifying_hz": (
            float(np.abs(d_first[q_idx]).mean()) if n_q else 0.0
        ),
        "candidate_set_null_mean_abs_hz": (
            # Same DNs, same-stimulus cross-seed C difference: if the
            # qualifying set were chance selections its signal would not
            # exceed this (selection on |d| can only inflate the null via
            # rate heterogeneity, so this comparison is conservative).
            float(np.abs(null_c[q_idx]).mean())
            if n_q and null_c is not None
            else None
        ),
        "signed_pop_per_seed_hz": signed_pop_per_seed,
        "signed_pop_cross_seed_null": pop_null,
        "median_sustained_fraction": median_frac,
        "seeds_used": [int(s) for s in seeds],
    }
    out["reproducibility_null"] = null_stats
    out["go_criterion"] = {
        "thresholds": {
            "min_descending_neurons": GO_MIN_DNS,
            "min_sustained_differential_hz": GO_MIN_DIFF_HZ,
            "min_split_half_consistency": GO_MIN_SPLIT_CONSISTENCY,
            "min_sustained_fraction_of_transient": GO_MIN_SUSTAINED_FRACTION,
            "sustained_window": "last 50% of hold",
            "transient_window_ms": ONSET_TICKS * tick_ms,
            "sign_consistency": "same differential sign in every seed replicate",
        },
        "checks": checks,
        "verdict": "PASS" if go_pass else "FAIL",
    }
    out["top20_dn_by_abs_differential"] = top20
    return out


def _analyze_sweeps(trials: dict, groups: Groups) -> dict:
    """E/F: onset transient vs sustained plateau during drift; G/H controls.

    ``trials`` maps label -> {seed: trial_data}; numeric summaries are
    averaged over seed replicates.
    """
    out: dict = {}
    sides = np.asarray(groups.dn_sides, dtype=object)

    def _mean_over_seeds(label: str, fn) -> dict:
        reps = trials.get(label) or {}
        if not reps:
            return {}
        per_seed = [fn(tr) for _, tr in sorted(reps.items())]
        keys = per_seed[0].keys()
        avg = {}
        for k in keys:
            vals = [d[k] for d in per_seed]
            if all(isinstance(v, (int, float)) and np.isfinite(v) for v in vals):
                avg[k] = float(np.mean(vals))
            else:
                avg[k] = vals[0]
        return avg

    for label in ("E_sweep_1_to_2", "F_sweep_2_to_1"):
        if label not in trials:
            continue

        def _sweep_stats(tr):
            n_ticks, tick_ms = tr["n_ticks"], tr["tick_ms"]
            onset = slice(0, min(ONSET_TICKS, n_ticks))
            plateau = slice(max(0, n_ticks - 25), n_ticks)  # last 0.5 s
            r_on = float(_rate(tr["arrays"]["dn"], onset, tick_ms).mean())
            r_pl = float(_rate(tr["arrays"]["dn"], plateau, tick_ms).mean())
            quarters = []
            for q in range(4):
                w = slice(q * n_ticks // 4, (q + 1) * n_ticks // 4)
                quarters.append(float(_rate(tr["arrays"]["dn"], w, tick_ms).mean()))
            third = slice(0, n_ticks // 3)
            last = slice(2 * n_ticks // 3, n_ticks)
            r_first = _rate(tr["arrays"]["dn"], third, tick_ms)
            r_last = _rate(tr["arrays"]["dn"], last, tick_ms)
            signed_start = float(r_first[sides == "R"].mean() - r_first[sides == "L"].mean())
            signed_end = float(r_last[sides == "R"].mean() - r_last[sides == "L"].mean())
            return {
                "dn_onset_hz": r_on,
                "dn_plateau_hz": r_pl,
                "onset_to_plateau_ratio": r_on / r_pl if r_pl > 0 else float("inf"),
                "dn_rate_by_quarter_hz": quarters,
                "signed_pop_first_third_hz": signed_start,
                "signed_pop_last_third_hz": signed_end,
            }

        stats = _mean_over_seeds(label, _sweep_stats)
        if stats:
            out[label] = stats

    if "G_reversal_mid_recording" in trials:
        def _g_stats(tr):
            n_ticks, tick_ms = tr["n_ticks"], tr["tick_ms"]
            half = n_ticks // 2
            seg = max(1, half // 2)
            segs = []
            for s in (slice(0, seg), slice(half - seg, half), slice(half, half + seg), slice(n_ticks - seg, n_ticks)):
                segs.append(float(_rate(tr["arrays"]["dn"], s, tick_ms).mean()))
            return {
                "dn_rate_segments_hz": segs,
                "reversal_delta_hz": segs[3] - segs[0],
            }

        stats = _mean_over_seeds("G_reversal_mid_recording", _g_stats)
        if stats:
            stats["description"] = "move L->R then R->L; segments: start/mid1/mid2/end (seed-averaged)"
            out["G_reversal_mid_recording"] = stats

    if "H_onset_offset" in trials:
        def _h_stats(tr):
            n_ticks, tick_ms = tr["n_ticks"], tr["tick_ms"]
            third = n_ticks // 3
            r_base1 = _rate(tr["arrays"]["dn"], slice(0, third), tick_ms)
            r_on = _rate(tr["arrays"]["dn"], slice(third, 2 * third), tick_ms)
            r_base2 = _rate(tr["arrays"]["dn"], slice(2 * third, n_ticks), tick_ms)
            r_base = (r_base1 + r_base2) / 2.0
            dn_on_delta = float(r_on.mean() - r_base.mean())
            n_on = int((np.abs(r_on - r_base) >= GO_MIN_DIFF_HZ).sum())
            o_base1 = _rate(tr["arrays"]["optic"], slice(0, third), tick_ms)
            o_on = _rate(tr["arrays"]["optic"], slice(third, 2 * third), tick_ms)
            o_base2 = _rate(tr["arrays"]["optic"], slice(2 * third, n_ticks), tick_ms)
            optic_on_delta = float(o_on.mean() - (o_base1.mean() + o_base2.mean()) / 2.0)
            return {
                "dn_population_onset_delta_hz": dn_on_delta,
                "dn_onset_responders_ge_0p5hz": float(n_on),
                "optic_sample_onset_delta_hz": optic_on_delta,
            }

        stats = _mean_over_seeds("H_onset_offset", _h_stats)
        if stats:
            stats["response_present"] = bool(
                abs(stats["dn_population_onset_delta_hz"]) >= 0.2
                or stats["dn_onset_responders_ge_0p5hz"] >= GO_MIN_DNS
            )
            out["H_onset_offset"] = stats
    return out


def analyze_battery(out_dir: Path, manifest: dict) -> dict:
    """Full analysis from the saved npz files; returns the report dict."""
    groups = Groups.__new__(Groups)  # rebuilt from groups.npz (no graph needed)
    g = np.load(out_dir / "groups.npz", allow_pickle=False)
    groups.dn = g["dn"]
    groups.dn_sides = np.asarray(g["dn_sides"], dtype=object)
    groups.dn_body_ids = g["dn_body_ids"]
    groups.dn_left = groups.dn[np.asarray(groups.dn_sides == "L")]
    groups.dn_right = groups.dn[np.asarray(groups.dn_sides == "R")]
    groups.r1r6 = g["r1r6"]
    groups.optic = g["optic"]
    groups.lamina = g["lamina"]
    n_neurons = int(manifest["config"]["graph"]["neuron_count"])

    labels = [s["label"] for s in calibration_battery()]
    trials = {}
    for label in labels:
        reps = _load_replicates(out_dir, label)
        if reps:
            trials[label] = reps

    trial_rows = [
        _trial_summary(tr, groups, n_neurons)
        for label in labels
        if label in trials
        for _, tr in sorted(trials[label].items())
    ]

    report: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "battery_dir": str(out_dir),
        "manifest": manifest,
        "per_trial": trial_rows,
    }

    holds = _analyze_holds(trials, groups)
    report["hold_analysis"] = holds
    report["sweep_and_controls"] = _analyze_sweeps(trials, groups)

    # Network sanity: trial A (no-target baseline) when present, otherwise
    # every recorded trial must sit inside the band.
    sanity = {"band_hz": list(NETWORK_RATE_BAND_HZ)}
    if "A_black_field" in trials:
        row = next(r for r in trial_rows if r["label"] == "A_black_field")
        rate = row["mean_network_hz"]
        sanity["mean_network_hz_trial_A"] = rate
        sanity["in_band"] = bool(
            NETWORK_RATE_BAND_HZ[0] <= rate <= NETWORK_RATE_BAND_HZ[1]
        )
        sanity["first_quarter_hz"] = row["network_first_quarter_hz"]
        sanity["last_quarter_hz"] = row["network_last_quarter_hz"]
        sanity["runaway"] = bool(
            row["network_last_quarter_hz"] > RUNAWAY_FACTOR * max(row["network_first_quarter_hz"], 1e-9) + 0.5
        )
        sanity["verdict"] = (
            "PASS" if sanity["in_band"] and not sanity["runaway"] else "FAIL"
        )
    if trial_rows:
        rates = [r["mean_network_hz"] for r in trial_rows]
        sanity["mean_network_hz_all_trials_min"] = min(rates)
        sanity["mean_network_hz_all_trials_max"] = max(rates)
        sanity["in_band_all_trials"] = bool(
            all(NETWORK_RATE_BAND_HZ[0] <= r <= NETWORK_RATE_BAND_HZ[1] for r in rates)
        )
        if "verdict" not in sanity:
            sanity["verdict"] = "PASS" if sanity["in_band_all_trials"] else "FAIL"
    report["network_sanity"] = sanity

    _write_dn_csv(out_dir, trials, groups)
    return report


def _write_dn_csv(out_dir: Path, trials: dict, groups: Groups) -> None:
    """Per-DN C-vs-D differential table for Stage 6 screening (per seed)."""
    if not {"C_side1_held", "D_side2_held"} <= set(trials):
        return
    seeds = sorted(set(trials["C_side1_held"]) & set(trials["D_side2_held"]))
    if not seeds:
        return
    tick_ms = trials["C_side1_held"][seeds[0]]["tick_ms"]

    def plateau_rates(label: str, seed: int) -> np.ndarray:
        tr = trials[label][seed]
        pl, _, _ = _plateau_slices(tr["n_ticks"])
        return _rate(tr["arrays"]["dn"], pl, tr["tick_ms"])

    def onset_rates(label: str, seed: int) -> np.ndarray:
        tr = trials[label][seed]
        onset = slice(0, min(ONSET_TICKS, tr["n_ticks"]))
        return _rate(tr["arrays"]["dn"], onset, tr["tick_ms"])

    rates_c = {s: plateau_rates("C_side1_held", s) for s in seeds}
    rates_d = {s: plateau_rates("D_side2_held", s) for s in seeds}
    diffs = {s: rates_d[s] - rates_c[s] for s in seeds}
    d_first = diffs[seeds[0]]
    sign_consistent = np.ones(d_first.shape, dtype=bool)
    for s in seeds[1:]:
        sign_consistent &= np.sign(diffs[s]) == np.sign(d_first)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = {
            s: np.where(
                np.abs(onset_rates("D_side2_held", s) - onset_rates("C_side1_held", s)) < 1e-9,
                1.0,
                np.abs(diffs[s])
                / np.abs(onset_rates("D_side2_held", s) - onset_rates("C_side1_held", s)),
            )
            for s in seeds
        }

    path = out_dir / "dn_differential.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        header = ["body_id", "node_index", "side"]
        for s in seeds:
            header += [
                f"rate_left_target_hz_s{s}", f"rate_right_target_hz_s{s}",
                f"differential_hz_s{s}", f"onset_differential_hz_s{s}",
                f"sustained_fraction_s{s}",
            ]
        header += ["sign_consistent_across_seeds", "min_abs_differential_hz"]
        w.writerow(header)
        for i in range(groups.dn.size):
            row = [
                int(groups.dn_body_ids[i]),
                int(groups.dn[i]),
                str(groups.dn_sides[i]),
            ]
            for s in seeds:
                t_diff = onset_rates("D_side2_held", s) - onset_rates("C_side1_held", s)
                row += [
                    f"{rates_c[s][i]:.4f}",
                    f"{rates_d[s][i]:.4f}",
                    f"{diffs[s][i]:.4f}",
                    f"{t_diff[i]:.4f}",
                    f"{frac[s][i]:.4f}",
                ]
            row += [
                bool(sign_consistent[i]),
                f"{min(abs(diffs[s][i]) for s in seeds):.4f}",
            ]
            w.writerow(row)


# ---------------------------------------------------------------------------
# printing
# ---------------------------------------------------------------------------


def print_trial_table(rows: list[dict]) -> None:
    hdr = (
        f"{'trial':<26}{'sim s':>6}{'wall s':>8}{'spikes':>10}"
        f"{'net Hz':>8}{'R1-R6 Hz':>10}{'optic Hz':>10}{'lamina Hz':>10}"
        f"{'DN Hz':>8}{'DN_L Hz':>9}{'DN_R Hz':>9}"
    )
    print("\n" + "=" * len(hdr))
    print("PER-TRIAL SUMMARY (plateau = last 50% of each trial)")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        label = r["label"] + (f" s{r['seed']}" if r.get("seed") is not None else "")
        print(
            f"{label:<26}{r['duration_s']:>6.1f}{r['wall_s']:>8.1f}"
            f"{r['total_spikes']:>10,}{r['mean_network_hz']:>8.3f}"
            f"{r['r1r6_hz_plateau']:>10.3f}{r['optic_hz_plateau']:>10.3f}"
            f"{r['lamina_hz_plateau']:>10.3f}{r['dn_hz_plateau']:>8.3f}"
            f"{r['dn_left_hz_plateau']:>9.3f}{r['dn_right_hz_plateau']:>9.3f}"
        )
    print("=" * len(hdr))


def print_verdict(report: dict) -> None:
    holds = report.get("hold_analysis", {})
    if "go_criterion" not in holds:
        print("\nGO criterion: trials B/C/D missing — not evaluated")
        return
    go = holds["go_criterion"]
    lat = holds["lateralization"]
    print("\n" + "=" * 72)
    print("GO CRITERION (PLAN §19, operationalized)")
    for k, v in go["checks"].items():
        print(f"  [{'x' if v else ' '}] {k}")
    print(
        f"  qualifying DNs: {lat['n_dn_qualifying_side_assigned']} side-assigned "
        f"({lat['n_dn_qualifying_all']} incl. side M/unknown)"
    )
    print(f"  lateralization score: {lat['lateralization_score_hz']:+.4f} Hz")
    if "split_half_consistent_fraction" in lat:
        print(
            f"  split-half consistency: "
            f"{lat['split_half_consistent_fraction']*100:.1f}%  |  "
            f"median sustained fraction: {lat['median_sustained_fraction']:.3f}"
        )
    else:
        print(
            f"  median sustained fraction: {lat['median_sustained_fraction']:.3f}  |  "
            f"seeds: {lat.get('seeds_used')}"
        )
    print(f"  network sanity: {report['network_sanity'].get('verdict', 'n/a')}")
    print(f"  >>> VERDICT: {go['verdict']} <<<")
    print("=" * 72)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def _effective_configs(args) -> tuple[dict, dict, dict]:
    vision = dict(_config.load_yaml("vision"))
    brain = dict(_config.load_yaml("brain"))
    graph_cfg = dict(_config.load_yaml("graph"))
    # CLI overrides (calibration only; the FROZEN winner is written to the
    # YAMLs at the end of Stage 5 — the manifest records what actually ran).
    if args.polarity:
        vision["target_polarity"] = args.polarity
    if args.background_drive is not None:
        vision["background_drive"] = args.background_drive
    if args.contrast_gain is not None:
        vision["contrast_gain"] = args.contrast_gain
    if args.background_rate_hz is not None:
        brain["background_rate_hz"] = args.background_rate_hz
    if args.background_gain is not None:
        brain["background_gain"] = args.background_gain
    return vision, brain, graph_cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="calibrate_vision.py",
        description="Visual calibration battery + GO analysis (Stage 5, PLAN §19).",
    )
    parser.add_argument(
        "--trials",
        default=None,
        help="comma-separated subset of A,B,C,D,E,F,G,H (default: all)",
    )
    parser.add_argument(
        "--label", default=None, help="iteration tag for the output directory"
    )
    parser.add_argument(
        "--polarity",
        choices=("bright_target", "dark_on_background"),
        default=None,
        help="override config/vision.yaml target_polarity for this run",
    )
    parser.add_argument("--background-drive", type=float, default=None,
                        help="override vision background_drive (I_bg)")
    parser.add_argument("--contrast-gain", type=float, default=None,
                        help="override vision contrast_gain")
    parser.add_argument("--background-rate-hz", type=float, default=None,
                        help="override brain background_rate_hz (Poisson)")
    parser.add_argument("--background-gain", type=float, default=None,
                        help="override brain background_gain (Poisson weight)")
    parser.add_argument("--input-lowpass-ms", type=float, default=None,
                        help="override vision input_lowpass_ms (calibration "
                             "lever, PLAN §18/§55; recorded in the manifest)")
    parser.add_argument("--hold-ticks", type=int, default=None,
                        help="held-stimulus length in 20 ms ticks (default "
                             f"{N_HOLD_TICKS} = 3 s; shot-noise lever, PLAN §19/§55)")
    parser.add_argument("--brain-seeds", type=str, default=None,
                        help="comma-separated brain seeds for replicate trials "
                             "(default: " + ",".join(str(s) for s in BRAIN_SEEDS)
                             + "); every trial runs once per seed")
    parser.add_argument("--report-only", default=None, metavar="DIR",
                        help="re-analyze an existing battery directory and exit")
    parser.add_argument("--processed-dir", default=None, metavar="DIR",
                        help="override the processed graph directory (default: "
                             "data/processed; used by the PLAN §52-D threshold "
                             "ladder to probe >=4/>=3 graphs built into "
                             "separate scratch dirs)")
    parser.add_argument("--extra-groups", default=None, metavar="NPZ",
                        help="optional .npz of named int64 node-index arrays "
                             "recorded per tick in addition to the fixed "
                             "groups (saved as x_<name> in the trial npz "
                             "files and groups.npz; §53 hop-diagnostic probe "
                             "extension, default unchanged)")
    args = parser.parse_args(argv)

    global PROCESSED_DIR
    if args.processed_dir:
        PROCESSED_DIR = Path(args.processed_dir)

    logging.getLogger("flypong").setLevel(logging.WARNING)

    if args.report_only:
        out_dir = Path(args.report_only)
        manifest = json.loads((out_dir / "battery_manifest.json").read_text())
        report = analyze_battery(out_dir, manifest)
        (out_dir / "calibration_report.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print_trial_table(report["per_trial"])
        print_verdict(report)
        print(f"\nreport: {out_dir / 'calibration_report.json'}")
        return 0

    vision, brain, graph_cfg = _effective_configs(args)
    if args.input_lowpass_ms is not None:
        vision["input_lowpass_ms"] = float(args.input_lowpass_ms)
    seeds = (
        [int(s) for s in args.brain_seeds.split(",") if s.strip()]
        if args.brain_seeds
        else list(BRAIN_SEEDS)
    )
    n_hold = int(args.hold_ticks) if args.hold_ticks is not None else N_HOLD_TICKS
    if n_hold < 2:
        parser.error("--hold-ticks must be >= 2")

    selection = None
    if args.trials:
        key = {"A": "A_black_field", "B": "B_centered", "C": "C_side1_held",
               "D": "D_side2_held", "E": "E_sweep_1_to_2", "F": "F_sweep_2_to_1",
               "G": "G_reversal_mid_recording", "H": "H_onset_offset"}
        selection = [key[c.strip().upper()] for c in args.trials.split(",") if c.strip()]

    battery = calibration_battery(n_hold=n_hold)
    if selection is not None:
        battery = [s for s in battery if s["label"] in selection]

    # Load data (one brain, one graph; PLAN §49 memory discipline).
    graph = ConnectomeGraph.load(PROCESSED_DIR)
    meta = pl.read_parquet(PROCESSED_DIR / "neuron_metadata.parquet")
    map_path = PROCESSED_DIR / "visual_input_map.parquet"
    groups = Groups(meta, graph)
    global _CURRENT_GROUPS
    _CURRENT_GROUPS = groups
    global _EXTRA_GROUPS
    _EXTRA_GROUPS = {}
    if args.extra_groups:
        with np.load(args.extra_groups, allow_pickle=False) as z:
            for name in z.files:
                if name in ("r1r6", "optic", "lamina", "dn"):
                    raise SystemExit(
                        f"extra group name {name!r} collides with a fixed "
                        "battery group; rename it"
                    )
                idx = np.unique(np.asarray(z[name]).astype(np.int64))
                if idx.size and (idx.min() < 0 or idx.max() >= graph.n_neurons):
                    raise SystemExit(
                        f"extra group {name!r} has node indices outside "
                        f"[0, {graph.n_neurons})"
                    )
                _EXTRA_GROUPS[name] = idx.astype(np.int64)

    graph_manifest = json.loads((PROCESSED_DIR / "graph_manifest.json").read_text())
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    dirname = f"vision_battery_{timestamp}" + (f"_{args.label}" if args.label else "")
    out_dir = CALIBRATION_DIR / dirname
    out_dir.mkdir(parents=True, exist_ok=True)
    groups.save(out_dir / "groups.npz")

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "iteration_label": args.label,
        "config": {
            "vision_effective": vision,
            "brain_effective": {
                k: brain[k]
                for k in (
                    "v_rest", "v_reset", "v_thresh", "tau_m_ms", "tau_syn_ms",
                    "refractory_ms", "delay_ms", "w_syn_mV", "dt_ms",
                    "background_rate_hz", "background_gain", "input_gain",
                    "input_drive_form", "v_snap_eps_mV", "g_snap_eps_mV",
                )
            },
            "graph": {
                "minimum_synapse_count": graph_manifest["minimum_synapse_count"],
                "edge_count": graph_manifest["edge_count"],
                "neuron_count": graph_manifest["neuron_count"],
                "weight_magnitude_policy": graph_manifest["weight_magnitude_policy"],
                "manifest_sha256": hashlib.sha256(
                    (PROCESSED_DIR / "graph_manifest.json").read_bytes()
                ).hexdigest(),
            },
        },
        "policy": {
            "reset_per_trial": True,
            "reset_rationale": (
                "fresh Retina (low-pass state) + fresh BrainState (membrane "
                "state, RNG) per trial — trials are independent and comparable "
                "(PLAN §37 reset policy analog); FROZEN for this battery"
            ),
            "brain_seeds": seeds,
            "brain_seeds_rationale": (
                "each trial runs once per seed; seeds are independent Poisson "
                "background realizations, and the GO criterion requires "
                "sign-consistent differentials across every seed replicate "
                "(iteration-2 false-positive GO lesson)"
            ),
            "n_hold_ticks": n_hold,
            "hold_duration_s": n_hold * TICK_MS / 1000.0,
            "optic_sample_seed": OPTIC_SAMPLE_SEED,
            "outer_tick_ms": TICK_MS,
            "drive_form": "retina.encode(error, dt_ms=20) passed as (indices, values)",
            "groups": {
                **groups.summary(),
                **{
                    f"extra_{name}": int(idx.size)
                    for name, idx in _EXTRA_GROUPS.items()
                },
            },
            "go_criterion_thresholds": {
                "min_descending_neurons": GO_MIN_DNS,
                "min_sustained_differential_hz": GO_MIN_DIFF_HZ,
                "min_split_half_consistency": GO_MIN_SPLIT_CONSISTENCY,
                "min_sustained_fraction_of_transient": GO_MIN_SUSTAINED_FRACTION,
            },
        },
        "trials": {},
    }

    total_wall0 = time.perf_counter()
    saved = []
    for schedule in battery:
        for seed in seeds:
            tr = run_trial(schedule, graph, brain, vision, map_path, seed=seed)
            np.savez_compressed(
                out_dir / f"trial_{tr['label']}_s{seed}.npz",
                errors=tr["errors"],
                total_spikes=tr["total_spikes"],
                drive_sum=tr["drive_sum"],
                n_ticks=tr["n_ticks"],
                tick_ms=tr["tick_ms"],
                duration_s=tr["duration_s"],
                wall_s=tr["wall_s"],
                **tr["arrays"],
            )
            manifest["trials"].setdefault(tr["label"], {})[str(seed)] = {
                "n_ticks": tr["n_ticks"],
                "duration_s": tr["duration_s"],
                "wall_s": round(tr["wall_s"], 2),
                "total_spikes": int(tr["total_spikes"].sum()),
            }
            saved.append((tr["label"], seed))
            print(
                f"  trial {tr['label']:<26} s{seed} {tr['duration_s']:5.1f} sim s "
                f"in {tr['wall_s']:7.1f} wall s | {int(tr['total_spikes'].sum()):,} spikes",
                flush=True,
            )
            del tr
            gc.collect()
    manifest["total_wall_s"] = round(time.perf_counter() - total_wall0, 1)
    (out_dir / "battery_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    report = analyze_battery(out_dir, manifest)
    (out_dir / "calibration_report.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"\nbattery dir: {out_dir}")
    print_trial_table(report["per_trial"])
    print_verdict(report)
    print(f"report: {out_dir / 'calibration_report.json'}")
    print(f"per-DN differential table: {out_dir / 'dn_differential.csv'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        raise SystemExit(130)
