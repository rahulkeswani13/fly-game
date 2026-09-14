"""Compact per-tick run recording (Stage 9; PLAN §46–47).

Every run writes a self-contained run directory (PLAN §46)::

    runs/<YYYYMMDD_HHMMSS>_<name>/
        config.json            full frozen config + seeds + graph threshold
                               + manifest hash + decoder info
        provenance.json        MaleCNS version, raw/processed hashes, git
                               commit, package versions, machine info
        summary.json           duration, ticks, score, hit/miss/serve counts,
                               wall-clock time, sim-s per wall-s
        ticks.npz              the exact PLAN §47 compact tick fields
        sampled_activity.npz   optional, bounded sampled-neuron activity

Only the §47 fields are saved per tick (time, ball state, paddles, actions,
output rates, scores, visual targets) — never all-neuron voltages or
unbounded spike history (PLAN §47). Memory is bounded by construction:
17 columns x 4 bytes = ~68 B per tick x 50 Hz = ~3.6 KB/s = ~13 MB per
simulated hour, so a growable-buffer recorder over hours of simulation is
negligible next to the graph arrays (PLAN §49).

Sampled neural telemetry (:meth:`RunRecorder.attach_sampled_activity`) is
separately bounded to at most 64 neurons per named set (PLAN §44: "do not
stream all 165k neurons"); ``sampled_activity.npz`` stores one float32 matrix
per set plus the recorded node indices.

This module performs NO rendering and never imports pygame (PLAN §45: the
renderer consumes the run log; simulation/recording is pygame-free). The
reader API is :meth:`RunRecorder.load` -> :class:`RecordedRun`, used by
:mod:`flypong.runtime.replay` and by the Stage 14 verification tests.

Determinism note (PLAN §48, §13): the recorder is a dumb sink — it stores the
values it is handed with the mandated dtypes and derives nothing else. The
replay of a recorded run is a replay of the genuine simulation; nothing here
recomputes physics or neural state.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import platform as _platform
import subprocess as _subprocess
import sys
import warnings
from dataclasses import dataclass, field as dc_field
from importlib import metadata as _metadata
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from flypong.config import repo_root
from flypong.logging_util import get_logger

__all__ = [
    "TICK_FIELDS",
    "TIME_FIELD",
    "INT_FIELDS",
    "MAX_SAMPLED_NEURONS",
    "DEFAULT_RUN_NAME",
    "RunRecorder",
    "RecordedRun",
]

log = get_logger(__name__)

#: The exact PLAN §47 compact tick-log field list, in order. Implemented
#: verbatim — the ticks.npz key set is exactly this list (plus any caller
#: ``extra`` scalar columns).
TICK_FIELDS: tuple[str, ...] = (
    "time",
    "ball_x",
    "ball_y",
    "ball_vx",
    "ball_vy",
    "paddle_a_y",
    "paddle_b_y",
    "action_a",
    "action_b",
    "left_rate_a",
    "right_rate_a",
    "left_rate_b",
    "right_rate_b",
    "score_a",
    "score_b",
    "visual_target_a",
    "visual_target_b",
)

#: Stored as float64 (simulated seconds; must not lose precision over hours).
TIME_FIELD = "time"
#: Stored as int32.
INT_FIELDS: tuple[str, ...] = ("score_a", "score_b")
#: Everything else (positions, velocities, actions, rates, visual targets)
#: is stored as float32.

#: Maximum neurons kept per sampled-activity set (PLAN §44 bounded telemetry).
MAX_SAMPLED_NEURONS = 64

#: Default directory name fragment when no explicit name is given.
DEFAULT_RUN_NAME = "match"

# Events observable on the PongState passed to append(); used only to derive
# summary hit/miss counts (PLAN §31) — the events themselves are NOT stored
# per tick (they are not §47 fields).
_HIT_EVENTS = ("paddle_hit_a", "paddle_hit_b")
_MISS_EVENTS = ("miss_left", "miss_right")

#: dtype per §47 field (time float64, scores int32, rest float32).
_FIELD_DTYPES: dict[str, np.dtype] = {
    **{name: np.dtype(np.float32) for name in TICK_FIELDS},
    TIME_FIELD: np.dtype(np.float64),
    **{name: np.dtype(np.int32) for name in INT_FIELDS},
}

#: Initial per-column capacity (rows); grows by doubling. 1024 rows = ~20 s.
_INITIAL_CAPACITY = 1024


# ----------------------------------------------------------------------
# Small growable column buffer (bounded memory, no Python-object rows)
# ----------------------------------------------------------------------


class _GrowableColumn:
    """One preallocated 1-D numpy column that doubles when full.

    Keeps per-tick appends O(1) amortized without building a Python list of
    scalars (memory stays a single contiguous array; PLAN §3.1).
    """

    __slots__ = ("data", "n")

    def __init__(self, dtype: np.dtype, capacity: int = _INITIAL_CAPACITY) -> None:
        self.data = np.empty(max(int(capacity), 1), dtype=dtype)
        self.n = 0

    def append(self, value: Any) -> None:
        if self.n == len(self.data):
            grown = np.empty(len(self.data) * 2, dtype=self.data.dtype)
            grown[: self.n] = self.data[: self.n]
            self.data = grown
        self.data[self.n] = value
        self.n += 1

    def array(self) -> np.ndarray:
        """Exact-length copy of the column so far."""
        return self.data[: self.n].copy()


class _GrowableMatrix:
    """Row-append 2-D float32 buffer for sampled activity (rows x neurons)."""

    __slots__ = ("data", "n", "k")

    def __init__(self, k: int, capacity: int = _INITIAL_CAPACITY) -> None:
        self.k = int(k)
        self.data = np.empty((max(int(capacity), 1), self.k), dtype=np.float32)
        self.n = 0

    def append(self, row: np.ndarray) -> None:
        if self.n == len(self.data):
            grown = np.empty((len(self.data) * 2, self.k), dtype=np.float32)
            grown[: self.n] = self.data[: self.n]
            self.data = grown
        self.data[self.n] = row
        self.n += 1

    def array(self) -> np.ndarray:
        return self.data[: self.n].copy()


# ----------------------------------------------------------------------
# JSON helpers
# ----------------------------------------------------------------------


def _jsonify(value: Any) -> Any:
    """Convert numpy / pathlib / mapping values into plain JSON-able types."""
    if isinstance(value, Mapping):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonify(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonify(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonify(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(_jsonify(payload), fh, indent=2, sort_keys=True)
        fh.write("\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _package_version(distribution: str) -> str:
    """Installed version of a distribution, without importing it.

    importlib.metadata is used (rather than importing modules) so this module
    never imports pygame — pygame use is confined to the renderer/replay
    modules (PLAN §45 boundary, task scope).
    """
    try:
        return _metadata.version(distribution)
    except Exception:  # noqa: BLE001 — provenance must never fail the run
        return "unknown"


def _git_commit(repo: Path) -> str:
    """Read-only ``git rev-parse HEAD``; 'unknown' outside a repo/failure."""
    try:
        out = _subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        commit = out.stdout.strip()
        return commit if commit else "unknown"
    except Exception:  # noqa: BLE001 — provenance is best-effort by design
        return "unknown"


def _machine_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": _platform.platform(),
        "machine": _platform.machine(),
        "python": sys.version.split()[0],
        "hostname": _platform.node(),
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["memory_total_bytes"] = int(vm.total)
        info["memory_available_bytes"] = int(vm.available)
    except Exception:  # noqa: BLE001 — psutil optional for provenance
        info["memory_total_bytes"] = None
    return info


def _graph_manifest(repo: Path) -> dict[str, Any] | None:
    """Load ``data/processed/graph_manifest.json`` if present (§46)."""
    path = repo / "data" / "processed" / "graph_manifest.json"
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _state_get(state: Any, key: str) -> Any:
    """Read ``key`` from a PongState-like object (dataclass or mapping)."""
    if isinstance(state, Mapping):
        return state[key]
    return getattr(state, key)


# ----------------------------------------------------------------------
# Reader API
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class RecordedRun:
    """Read-only view of a finished run directory (Stage 14 reader API).

    Attributes
    ----------
    run_dir:
        The run directory path.
    ticks:
        Dict of §47 field name -> 1-D numpy array (exact §47 dtypes), plus
        any ``extra`` columns the run recorded.
    sampled_activity:
        Optional dict of set name -> (rows, neurons) float32 matrix.
    sampled_indices:
        Optional dict of set name -> node indices recorded for that set.
    config, summary, provenance:
        The parsed JSON files (``config`` is the full config.json payload,
        including its ``run`` and ``config`` sub-objects).
    """

    run_dir: Path
    ticks: dict[str, np.ndarray] = dc_field(default_factory=dict)
    sampled_activity: dict[str, np.ndarray] = dc_field(default_factory=dict)
    sampled_indices: dict[str, np.ndarray] = dc_field(default_factory=dict)
    config: dict[str, Any] = dc_field(default_factory=dict)
    summary: dict[str, Any] = dc_field(default_factory=dict)
    provenance: dict[str, Any] = dc_field(default_factory=dict)

    @property
    def n_ticks(self) -> int:
        """Number of recorded outer ticks."""
        return int(len(self.ticks[TIME_FIELD])) if TIME_FIELD in self.ticks else 0

    @property
    def fields(self) -> tuple[str, ...]:
        """Recorded tick field names (§47 fields plus extras)."""
        return tuple(self.ticks.keys())

    def __getitem__(self, name: str) -> np.ndarray:
        return self.ticks[name]

    def __contains__(self, name: object) -> bool:
        return name in self.ticks

    def activity(self, name: str) -> np.ndarray | None:
        """Sampled activity matrix for ``name`` (or None if absent)."""
        return self.sampled_activity.get(name)

    @property
    def pong_config(self) -> dict[str, Any]:
        """The recorded ``pong`` config section (empty if absent)."""
        cfg = self.config.get("config", {})
        pong = cfg.get("pong", {}) if isinstance(cfg, Mapping) else {}
        return pong if isinstance(pong, dict) else {}

    @property
    def game_hz(self) -> float | None:
        """Recorded game_hz from the pong config, if present."""
        hz = self.pong_config.get("game_hz")
        try:
            return float(hz) if hz is not None else None
        except (TypeError, ValueError):
            return None

    @property
    def outer_dt_s(self) -> float | None:
        """Recorded outer_dt_s from the pong config, if present."""
        dt = self.pong_config.get("outer_dt_s")
        try:
            return float(dt) if dt is not None else None
        except (TypeError, ValueError):
            return None

    @property
    def mirror_fly_b(self) -> bool:
        """Whether fly B's egocentric view was mirrored (PLAN §35, default True)."""
        run = self.config.get("run", {})
        val = run.get("mirror_fly_b", True) if isinstance(run, Mapping) else True
        return bool(val)


# ----------------------------------------------------------------------
# Recorder
# ----------------------------------------------------------------------


class RunRecorder:
    """Record one run into a PLAN §46 run directory.

    Parameters
    ----------
    run_dir:
        Explicit run directory to write. If ``None`` (default) a new
        ``<root>/<YYYYMMDD_HHMMSS>_<name>`` directory is created, with a
        numeric ``_2``, ``_3``, ... suffix when the name collides.
    config:
        The full frozen configuration mapping for this run (typically the
        merged graph/brain/vision/decoder/pong dicts, but any mapping is
        accepted verbatim). Written to ``config.json``.
    version_label:
        Free-form runtime label (e.g. ``"V0"`` / ``"V1"``) recorded in
        config.json and summary.json.
    name:
        Directory-name fragment used when ``run_dir`` is None.
    root:
        Runs root directory (default ``<repo>/runs``).
    seeds:
        Optional seeds mapping (game_seed, brain_a_seed, brain_b_seed, ...)
        for config.json; defaults to the ``pong`` section's seed keys when
        present.
    graph_threshold:
        Edge-threshold override; defaults to the graph manifest's
        ``minimum_synapse_count``.
    graph_manifest_hash:
        Manifest hash override; defaults to sha256 of
        ``data/processed/graph_manifest.json``.
    decoder_info:
        Optional decoder description (IDs, bias/scale/smoothing) for
        config.json (PLAN §46).
    graph_manifest_path:
        Optional explicit path to the graph manifest.

    Notes
    -----
    ``append()`` buffers the exact §47 field list into growable numpy
    columns (float64 time, float32 everything else, int32 scores). Memory is
    bounded: ~68 B per tick x 50 Hz = ~13 MB per simulated hour.
    """

    def __init__(
        self,
        run_dir: str | Path | None = None,
        config: Mapping[str, Any] | None = None,
        version_label: str | None = None,
        *,
        name: str = DEFAULT_RUN_NAME,
        root: str | Path | None = None,
        seeds: Mapping[str, Any] | None = None,
        graph_threshold: int | None = None,
        graph_manifest_hash: str | None = None,
        decoder_info: Mapping[str, Any] | None = None,
        graph_manifest_path: str | Path | None = None,
    ) -> None:
        repo = repo_root()
        self._repo = repo
        self._started = _dt.datetime.now()

        if run_dir is not None:
            self.run_dir = Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
        else:
            runs_root = Path(root) if root is not None else repo / "runs"
            runs_root.mkdir(parents=True, exist_ok=True)
            self.run_dir = self._create_run_dir(runs_root, name or DEFAULT_RUN_NAME)

        self._config: dict[str, Any] = _jsonify(dict(config)) if config else {}
        self._version_label = version_label
        self._decoder_info = _jsonify(dict(decoder_info)) if decoder_info else None

        # Seeds: explicit argument wins, else pull the §39 pong seed keys.
        pong_cfg = self._config.get("pong", {})
        if not isinstance(pong_cfg, Mapping):
            pong_cfg = {}
        self._seeds: dict[str, Any] = dict(seeds) if seeds else {
            k: pong_cfg[k]
            for k in ("game_seed", "brain_a_seed", "brain_b_seed")
            if k in pong_cfg
        }

        # Graph manifest (may be absent — e.g. unit tests on tmp dirs).
        self._manifest_path = (
            Path(graph_manifest_path)
            if graph_manifest_path is not None
            else repo / "data" / "processed" / "graph_manifest.json"
        )
        self._manifest = _graph_manifest(repo) if self._manifest_path.is_file() else None
        self._graph_threshold = graph_threshold
        self._graph_manifest_hash = graph_manifest_hash

        # Growable tick buffers: one column per §47 field.
        self._columns: dict[str, _GrowableColumn] = {
            f: _GrowableColumn(_FIELD_DTYPES[f]) for f in TICK_FIELDS
        }
        # Optional extra scalar columns (caller-defined, float32).
        self._extra_columns: dict[str, _GrowableColumn] = {}
        self._extra_keys: tuple[str, ...] | None = None

        # Sampled activity sets: name -> (kept indices, original count, rows).
        self._sampled: dict[str, tuple[np.ndarray, int, _GrowableMatrix]] = {}

        # Wall-clock accounting (PLAN §13: sim and wall time are independent).
        self._wall_t0 = _dt.datetime.now()
        self._wall_clock_s: float | None = None

        # Summary metrics derived from observed events (caller summary wins).
        self._hit_count = 0
        self._miss_count = 0

        self._finalized = False

    # ------------------------------------------------------------------
    # Directory management
    # ------------------------------------------------------------------

    @staticmethod
    def _create_run_dir(runs_root: Path, name: str) -> Path:
        """Create ``runs/<YYYYMMDD_HHMMSS>_<name>`` with a collision-safe suffix."""
        safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in name.strip())
        safe = safe or DEFAULT_RUN_NAME
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"{stamp}_{safe}"
        candidate = runs_root / base
        suffix = 2
        while True:
            if not candidate.exists():
                candidate.mkdir(parents=True)
                return candidate
            candidate = runs_root / f"{base}_{suffix}"
            suffix += 1

    # ------------------------------------------------------------------
    # Per-tick recording
    # ------------------------------------------------------------------

    def append(
        self,
        t: float,
        state: Any,
        action_a: float,
        action_b: float,
        rates_a: tuple[float, float],
        rates_b: tuple[float, float],
        visual_target_a: float,
        visual_target_b: float,
        extra: Mapping[str, float] | None = None,
    ) -> None:
        """Buffer one outer tick (exact §47 field list).

        Parameters
        ----------
        t:
            Simulated time (s) of this tick (float64 storage).
        state:
            A :class:`~flypong.pong.env.PongState` (or mapping) providing
            ``ball_x, ball_y, ball_vx, ball_vy, paddle_a_y, paddle_b_y,
            score_a, score_b`` (and optionally ``last_event`` for summary
            hit/miss derivation).
        action_a, action_b:
            Signed paddle commands in [-1, 1].
        rates_a, rates_b:
            ``(left_rate, right_rate)`` output-rate pairs per fly.
        visual_target_a, visual_target_b:
            The exact values the runtime passed as ``error`` to
            :func:`~flypong.vision.observation.render_egocentric_view`
            (normalized egocentric error, pre-mirror). The replay re-renders
            the eye views from these — nothing about the visual stimulus is
            recomputed from geometry.
        extra:
            Optional mapping of extra scalar columns; the same key set must
            be used on every append (stored as float32).
        """
        if self._finalized:
            raise RuntimeError("RunRecorder is finalized; cannot append ticks")

        cols = self._columns
        cols[TIME_FIELD].append(float(t))
        cols["ball_x"].append(_state_get(state, "ball_x"))
        cols["ball_y"].append(_state_get(state, "ball_y"))
        cols["ball_vx"].append(_state_get(state, "ball_vx"))
        cols["ball_vy"].append(_state_get(state, "ball_vy"))
        cols["paddle_a_y"].append(_state_get(state, "paddle_a_y"))
        cols["paddle_b_y"].append(_state_get(state, "paddle_b_y"))
        cols["action_a"].append(float(action_a))
        cols["action_b"].append(float(action_b))
        cols["left_rate_a"].append(float(rates_a[0]))
        cols["right_rate_a"].append(float(rates_a[1]))
        cols["left_rate_b"].append(float(rates_b[0]))
        cols["right_rate_b"].append(float(rates_b[1]))
        cols["score_a"].append(_state_get(state, "score_a"))
        cols["score_b"].append(_state_get(state, "score_b"))
        cols["visual_target_a"].append(float(visual_target_a))
        cols["visual_target_b"].append(float(visual_target_b))

        if extra:
            keys = tuple(extra.keys())
            if self._extra_keys is None:
                self._extra_keys = keys
                self._extra_columns = {
                    k: _GrowableColumn(np.dtype(np.float32), cols[TIME_FIELD].n)
                    for k in keys
                }
            elif set(keys) != set(self._extra_keys):
                raise ValueError(
                    "extra columns must use the same key set on every append: "
                    f"expected {sorted(self._extra_keys)}, got {sorted(keys)}"
                )
            for k in keys:
                self._extra_columns[k].append(extra[k])

        # Derive summary counters from the observed event (never stored).
        try:
            event = str(_state_get(state, "last_event"))
        except (KeyError, AttributeError):
            event = "none"
        if event in _HIT_EVENTS:
            self._hit_count += 1
        elif event in _MISS_EVENTS:
            self._miss_count += 1

    # ------------------------------------------------------------------
    # Bounded sampled neural telemetry (PLAN §44)
    # ------------------------------------------------------------------

    def attach_sampled_activity(self, name: str, node_indices: Any) -> int:
        """Register a bounded sampled-neuron set; returns the kept count.

        ``node_indices`` may be any integer sequence (e.g. visual neurons,
        optic-lobe sample, descending readout). At most
        :data:`MAX_SAMPLED_NEURONS` (64) neurons are kept — the first 64 in
        the given order — with a :class:`UserWarning` when truncating
        (PLAN §44: bounded telemetry, never all 165k neurons).

        Activity rows are then written per outer tick via
        :meth:`append_activity`; only these sampled neurons ever reach
        ``sampled_activity.npz``.
        """
        if self._finalized:
            raise RuntimeError("RunRecorder is finalized; cannot attach sets")
        if name in self._sampled:
            raise ValueError(f"sampled activity set {name!r} already attached")

        idx = np.asarray(node_indices, dtype=np.int64).ravel()
        original = int(idx.size)
        if original > MAX_SAMPLED_NEURONS:
            warnings.warn(
                f"sampled activity set {name!r} requested {original} neurons; "
                f"capping at {MAX_SAMPLED_NEURONS} (PLAN §44 bounded telemetry)",
                UserWarning,
                stacklevel=2,
            )
            idx = idx[:MAX_SAMPLED_NEURONS]
        kept = int(idx.size)
        self._sampled[name] = (idx, original, _GrowableMatrix(kept))
        return kept

    def append_activity(self, name: str, counts_row: Any) -> None:
        """Append one per-outer-tick activity row for the set ``name``.

        The row may be the full neuron-count vector (it is sliced to the
        kept indices) or already the capped length. Stored as float32.
        """
        if self._finalized:
            raise RuntimeError("RunRecorder is finalized; cannot append activity")
        if name not in self._sampled:
            raise KeyError(f"sampled activity set {name!r} was never attached")

        idx, original, buf = self._sampled[name]
        row = np.asarray(counts_row, dtype=np.float32).ravel()
        if row.size == original and original != idx.size:
            row = row[idx]
        if row.size != idx.size:
            raise ValueError(
                f"activity row for set {name!r} has {row.size} entries; expected "
                f"{idx.size} (capped) or {original} (full population)"
            )
        buf.append(row)

    # ------------------------------------------------------------------
    # Finalization
    # ------------------------------------------------------------------

    def finalize(self, summary: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Write all run files; idempotent (double finalize is a no-op).

        Writes ``ticks.npz``, ``sampled_activity.npz`` (if any sets were
        attached), ``summary.json``, ``config.json`` and ``provenance.json``
        into the run directory, closes cleanly and returns the summary dict.

        ``summary`` (optional caller metrics, e.g. exact env counters)
        overrides the derived defaults key-by-key; the derived defaults fill
        everything the caller omits (PLAN §31 hit/miss/serve counts, scores,
        duration, wall-clock, sim-s per wall-s).
        """
        if self._finalized:
            return self._summary_payload(summary)
        self._finalized = True

        self._wall_clock_s = (_dt.datetime.now() - self._wall_t0).total_seconds()

        ticks_arrays = {name: col.array() for name, col in self._columns.items()}
        for name, col in self._extra_columns.items():
            ticks_arrays[name] = col.array()

        n_ticks = int(ticks_arrays[TIME_FIELD].size)

        # ---- ticks.npz (exact §47 fields + extras) --------------------
        np.savez(self.run_dir / "ticks.npz", **ticks_arrays)

        # ---- sampled_activity.npz (bounded sets only) -----------------
        if self._sampled:
            act_payload: dict[str, np.ndarray] = {}
            for name, (idx, _original, buf) in self._sampled.items():
                act_payload[name] = buf.array()
                act_payload[f"{name}_node_indices"] = idx.astype(np.int64)
            np.savez(self.run_dir / "sampled_activity.npz", **act_payload)

        # ---- summary.json ---------------------------------------------
        summary_payload = self._summary_payload(summary, ticks_arrays, n_ticks)
        _write_json(self.run_dir / "summary.json", summary_payload)

        # ---- config.json ----------------------------------------------
        _write_json(self.run_dir / "config.json", self._config_payload())

        # ---- provenance.json ------------------------------------------
        _write_json(self.run_dir / "provenance.json", self._provenance_payload())

        log.info(
            "run finalized: %s (%d ticks, %.2f s simulated, %.1f s wall)",
            self.run_dir,
            n_ticks,
            summary_payload["simulated_duration_s"],
            summary_payload["wall_clock_s"],
        )
        return summary_payload

    def _summary_payload(
        self,
        summary: Mapping[str, Any] | None = None,
        ticks_arrays: dict[str, np.ndarray] | None = None,
        n_ticks: int | None = None,
    ) -> dict[str, Any]:
        """Derived PLAN §31/§49 summary; caller ``summary`` keys win."""
        if ticks_arrays is None:
            ticks_arrays = {name: col.array() for name, col in self._columns.items()}
            for name, col in self._extra_columns.items():
                ticks_arrays[name] = col.array()
        if n_ticks is None:
            n_ticks = int(ticks_arrays[TIME_FIELD].size)

        times = ticks_arrays[TIME_FIELD]
        duration = float(times[-1]) if n_ticks else 0.0
        score_a = int(ticks_arrays["score_a"][-1]) if n_ticks else 0
        score_b = int(ticks_arrays["score_b"][-1]) if n_ticks else 0

        miss_count = self._miss_count
        hit_count = self._hit_count
        # serve_count = misses + 1 (the initial serve) per the env's counter
        # semantics; a caller-supplied exact value always wins below.
        derived: dict[str, Any] = {
            "simulated_duration_s": duration,
            "outer_ticks": int(n_ticks),
            "score_a": score_a,
            "score_b": score_b,
            "hit_count": int(hit_count),
            "miss_count": int(miss_count),
            "serve_count": int(miss_count + 1) if n_ticks else 0,
            "wall_clock_s": float(self._wall_clock_s or 0.0),
            "sim_s_per_wall_s": (
                round(duration / self._wall_clock_s, 6)
                if (self._wall_clock_s or 0.0) > 0.0
                else None
            ),
            "game_hz": self._pong_value("game_hz"),
            "outer_dt_s": self._pong_value("outer_dt_s"),
            "version_label": self._version_label,
            "run_dir": str(self.run_dir),
            "finalized_at": _dt.datetime.now().isoformat(timespec="seconds"),
        }
        payload = dict(derived)
        if summary:
            payload.update(_jsonify(dict(summary)))
        return payload

    def _pong_value(self, key: str) -> Any:
        pong = self._config.get("pong", {})
        return pong.get(key) if isinstance(pong, Mapping) else None

    def _config_payload(self) -> dict[str, Any]:
        """config.json: frozen config + seeds + threshold + hash + decoder."""
        manifest = self._manifest or {}
        threshold = self._graph_threshold
        if threshold is None:
            threshold = manifest.get("minimum_synapse_count")
        manifest_hash = self._graph_manifest_hash
        if manifest_hash is None and self._manifest_path.is_file():
            try:
                manifest_hash = _sha256_file(self._manifest_path)
            except OSError:
                manifest_hash = None

        run_section: dict[str, Any] = {
            "version_label": self._version_label,
            "created_at": self._started.isoformat(timespec="seconds"),
            "run_dir": str(self.run_dir),
            "seeds": self._seeds,
            "graph_threshold": threshold,
            "graph_manifest_hash": manifest_hash,
            "decoder_info": self._decoder_info,
            # Frozen §35 symmetry default; a runtime may override via its
            # config (key ``mirror_fly_b``) — recorded so replay can re-render
            # the exact injected eye views.
            "mirror_fly_b": bool(self._config.get("mirror_fly_b", True)),
        }
        return {"run": run_section, "config": self._config}

    def _provenance_payload(self) -> dict[str, Any]:
        """provenance.json (PLAN §46): dataset hashes, git, packages, machine."""
        manifest = self._manifest or {}
        return {
            "malecns_version": manifest.get("malecns_version") or manifest.get("dataset"),
            "dataset": manifest.get("dataset"),
            "graph_threshold": manifest.get("minimum_synapse_count"),
            "raw_file_hashes": manifest.get("raw_file_hashes", {}),
            "processed_file_hashes": manifest.get("processed_file_hashes", {}),
            "graph_manifest_path": (
                str(self._manifest_path) if self._manifest_path.is_file() else None
            ),
            "git_commit": _git_commit(self._repo),
            "packages": {
                "python": _platform.python_version(),
                "numpy": _package_version("numpy"),
                "pygame": _package_version("pygame"),
                "pyarrow": _package_version("pyarrow"),
            },
            "machine": _machine_info(),
        }

    # ------------------------------------------------------------------
    # Lifecycle conveniences
    # ------------------------------------------------------------------

    def __enter__(self) -> "RunRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._finalized:
            self.finalize()

    # ------------------------------------------------------------------
    # Reader API
    # ------------------------------------------------------------------

    @staticmethod
    def load(run_dir: str | Path) -> RecordedRun:
        """Load a finished run directory into a :class:`RecordedRun`.

        Raises
        ------
        FileNotFoundError
            If the directory or any of the four PLAN §46 core files
            (ticks.npz, config.json, summary.json, provenance.json) is
            missing. ``sampled_activity.npz`` is optional.
        """
        d = Path(run_dir)
        if not d.is_dir():
            raise FileNotFoundError(f"run directory not found: {d}")

        required = {
            "ticks.npz": d / "ticks.npz",
            "config.json": d / "config.json",
            "summary.json": d / "summary.json",
            "provenance.json": d / "provenance.json",
        }
        for label, path in required.items():
            if not path.is_file():
                raise FileNotFoundError(f"run {d} is missing {label}")

        ticks: dict[str, np.ndarray] = {}
        with np.load(d / "ticks.npz", allow_pickle=False) as z:
            for key in z.files:
                ticks[key] = z[key]

        activity: dict[str, np.ndarray] = {}
        indices: dict[str, np.ndarray] = {}
        act_path = d / "sampled_activity.npz"
        if act_path.is_file():
            with np.load(act_path, allow_pickle=False) as z:
                for key in z.files:
                    if key.endswith("_node_indices"):
                        indices[key[: -len("_node_indices")]] = z[key]
                    else:
                        activity[key] = z[key]

        def _read_json(name: str) -> dict[str, Any]:
            with (d / name).open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}

        return RecordedRun(
            run_dir=d,
            ticks=ticks,
            sampled_activity=activity,
            sampled_indices=indices,
            config=_read_json("config.json"),
            summary=_read_json("summary.json"),
            provenance=_read_json("provenance.json"),
        )
