"""Retinal encoding: the frozen visual-field -> photoreceptor mapping + encoder
(Stage 4; PLAN §17 Option A, §18).

The mapping is adapted from WING (``jaredpalmer/fly-dating-app``, MIT via
``nftechie/stonkfly`` — attribution in ``THIRD_PARTY.md``), verified against
the MaleCNS v1.0 annotations, and FROZEN before any Pong evaluation. It is
never learned from Pong score (PLAN §17, §54).

The adapted WING scheme (``flywirehead/neural/prepare.py`` for R1-R6,
``flywirehead/neural/visual.py`` for R8)
---------------------------------------------------------------------------

1. MaleCNS photoreceptors carry no optic-lobe hex coordinates of their own
   (``assignedOlHex1/2`` are null on every R1-R6/R8p/R8y row). WING therefore
   *infers* each photoreceptor's ommatidial column from its wiring:
   - R1-R6: the modal ``(assignedOlHex1, assignedOlHex2)`` coordinate over
     ALL outgoing contacts onto hex-annotated L1/L2/L3 lamina anchors,
     weighted by synaptic contact count;
   - R8p/R8y: the modal coordinate over ALL outgoing contacts onto ANY
     hex-annotated target (contact-count votes; WING votes with ``abs(weight)``
     which is proportional to contact count, so the modal column is identical).
   We stream the same released edge table (no minimum-synapse threshold — the
   same "all contacts" rule WING uses) and reproduce both rules.
2. Columns are embedded on the axial hex grid exactly as WING:
   ``x = hex1 - 0.5*hex2``, ``y = (sqrt(3)/2)*hex2``.
3. Per eye (photoreceptor eye side = ``rootSide``; their ``somaSide`` is
   mostly null), WING min-max normalizes x/y over that eye's mapped R1-R6 and
   applies its experimental overlapping two-eye display viewport:
   left eye to image coordinate u in [0.00, 0.60], right eye horizontally
   mirrored to u in [0.40, 1.00] (``u = 0.40 + 0.60*(1 - z_x)``), and
   ``v = 1 - z_y``. R8 columns reuse the R1-R6 per-eye bounds so R8 never
   gets a separately stretched eye (WING ``visual.py``).
4. We store one panoramic egocentric field per fly: the left eye tiles the
   left portion of the image, the right eye the right portion, both frontal
   margins meeting near the center — matching the convention that
   ``e > 0`` is the right side of the fly's visual field. Stored coordinates:
   ``vf_x = 2u - 1`` in [-1, 1] and ``vf_y = 2v - 1`` (vf_y is recorded for
   completeness; V0/V1 pin the target to the vertical center so only vf_x
   carries signal).

Documented deviations from WING (for determinism/simplicity, behavior-preserving)
---------------------------------------------------------------------------------
* Modal-column ties are broken by ``(count desc, hex1 asc, hex2 asc)`` — an
  explicit order-independent rule (WING's ``max`` keeps first insertion order).
* The R8 vote weight is the raw contact count rather than ``abs(weight)``;
  the two are proportional, so the modal column and confidence ranking agree.
* The synthesized 128x64 image is treated directly as linear intensity
  (``pixel/255``); WING additionally applies an sRGB->linear transfer because
  its frames are natural RGB images. For our synthetic Gaussian target the
  transfer would only rescale the profile, so it is dropped and documented.
* WING drives photoreceptors with a Michaelis-Menten luminance drive inside
  its kernel; this project's frozen drive form is ``injected_current``
  (``config/brain.yaml``), so the encoder outputs ``filtered_intensity *
  input_gain`` currents (PLAN §18 low-pass, gain from ``brain.yaml
  input_gain``).

Encoder polarity + tonic background (Stage 5; PLAN §18, §19, §52-D)
-------------------------------------------------------------------
All 3,377 R1-R6 are ``consensus_nt = histamine`` -> edge sign −1 under the
frozen §10 policy, so a BRIGHT target produces purely inhibitory drive
downstream. In this LIF baseline (``v_rest == v_reset``, ``v_thresh`` above
rest) inhibition alone can never make a downstream neuron spike, and Stage 3
integration confirmed exactly that (PLAN §52 Failure D). The sanctioned fix
(§52-D "baseline tonic input assumptions") is to encode the target as a
*contrast on a tonic photoreceptor background*:

    drive_i = background_drive − contrast_gain * filtered_intensity_i

i.e. the scene is uniform illumination (``background_drive``, a tonic current
to every driven photoreceptor) and the target is a DARK spot that *removes*
drive at its retinotopic location. Because the histaminergic synapse is
sign-inverting, fewer photoreceptor spikes at the target means *disinhibition*
of exactly the lamina neurons below it — the biologically consistent polarity
for this connectome's sign table. A target-absent scene (``stimulus=None``)
is uniform background illumination: ``drive = background_drive`` everywhere.
The kernel's own documented Poisson background mechanism
(``config/brain.yaml`` ``background_rate_hz``/``background_gain``; philshiu
``PoissonInput`` semantics) supplies the excitatory tonic/noise baseline that
lets disinhibition express itself as spiking. Both levers are §18-sanctioned
"stable measurable visual responses" parameters: they are calibrated ONLY
against the fixed §19 battery and FROZEN afterward, never against Pong
outcomes (§54).

``target_polarity: "bright_target"`` (the Stage 4 default,
``values = filtered_intensity * input_gain``) remains available unchanged for
comparison runs and the Stage 4 tests.

R1-R6 vs R8
-----------
V0/V1 drive R1-R6 only (``driven_kinds`` in ``config/vision.yaml``). R8p/R8y
columns are still mapped with WING's rule and stored in the map file
(``wired=true``) so later stages can enable them without rebuilding; the
drive selection is data, not code (PLAN §17).

Memory safety (PLAN §9): the 1.05 GB connectivity feather is streamed record
batch by record batch (same pattern as ``flypong.connectome.preprocess``);
only per-batch int64 views plus the small vote dictionaries are held.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.ipc as ipc

from flypong import config as _config
from flypong.connectome.annotations import PHOTORECEPTOR_TYPES, map_body_ids
from flypong.vision.observation import render_egocentric_view

__all__ = [
    "PHOTORECEPTOR_KINDS",
    "POLARITIES",
    "R16_ANCHOR_TYPES",
    "Retina",
    "build_visual_input_map",
    "infer_column_votes",
    "visual_input_map_schema",
]

#: Photoreceptor kinds handled by the mapping (same strings as the
#: annotations ``type`` column; re-exported from the connectome module).
PHOTORECEPTOR_KINDS = tuple(PHOTORECEPTOR_TYPES)

#: Lamina anchor types for the R1-R6 column vote (WING prepare.py).
R16_ANCHOR_TYPES = ("L1", "L2", "L3")

#: Axial hex grid embedding (WING prepare.py): x = h1 - 0.5*h2.
_SQRT3_2 = math.sqrt(3.0) / 2.0

#: Outer-tick duration used when the caller does not pass one (PLAN §14:
#: OUTER_DT = 20 ms). Callers should pass their actual outer timestep.
OUTER_DT_MS = 20.0

#: Encoder polarities (Stage 5). ``bright_target``: values = filtered *
#: input_gain (Stage 4 frozen form). ``dark_on_background``: the target is a
#: dark spot on tonic illumination — values = (background_drive −
#: contrast_gain * filtered) * input_gain (see module docstring, §52-D).
POLARITIES = ("bright_target", "dark_on_background")

#: Number of image rows averaged around the vertical center when sampling
#: (the target sits at the vertical center; a 3-row band reduces aliasing).
SAMPLE_BAND_ROWS = 3

#: Connectivity edge file streamed for the column votes (same file as Stage 2).
EDGES_FILENAME = "connectome-weights-male-cns-v1.0-minconf-0.5.feather"
ANNOTATIONS_FILENAME = "body-annotations-male-cns-v1.0-minconf-0.5.feather"

#: Cap for one in-memory batch slice (same policy as preprocess, PLAN §9).
_MAX_BATCH_ROWS = 1_000_000

#: Parquet schema of the frozen visual input map.
_MAP_COLUMNS = (
    "node_index",    # uint32, position in body_ids.npy / neuron_metadata.parquet
    "body_id",       # uint64 MaleCNS body ID
    "kind",          # "R1-R6" | "R8p" | "R8y"
    "eye",           # "L" | "R" (from root_side) or null
    "wired",         # bool: has a visual-field coordinate
    "vf_x",          # float32 in [-1, 1]; NaN when not wired
    "vf_y",          # float32 in [-1, 1]; NaN when not wired (unused in V0/V1)
    "hex1",          # float32 assignedOlHex1 of the modal column; NaN if none
    "hex2",          # float32 assignedOlHex2 of the modal column; NaN if none
    "confidence",    # float32 modal vote / total vote weight; NaN if none
)

# Frozen viewport constants (mirrored in config/vision.yaml; the YAML values
# win when present so the frozen artifact and the config cannot drift).
_FROZEN_EYE_AXIS = "axial_cartesian"
_FROZEN_LEFT_SPAN = 0.60
_FROZEN_RIGHT_OFFSET = 0.40
_FROZEN_RIGHT_MIRRORED = True


def visual_input_map_schema() -> pl.Schema:
    """Polars schema of the frozen visual input map parquet."""
    return pl.Schema(
        {
            "node_index": pl.UInt32,
            "body_id": pl.UInt64,
            "kind": pl.Utf8,
            "eye": pl.Utf8,
            "wired": pl.Boolean,
            "vf_x": pl.Float32,
            "vf_y": pl.Float32,
            "hex1": pl.Float32,
            "hex2": pl.Float32,
            "confidence": pl.Float32,
        }
    )


# ---------------------------------------------------------------------------
# WING-adapted column inference (raw annotations + streamed raw edges)
# ---------------------------------------------------------------------------


def _edge_column(batch: pa.RecordBatch, index: int, name: str) -> np.ndarray:
    """Extract a non-null int64 numpy view for one edge column (PLAN §56.2)."""
    col = batch.column(index)
    if col.null_count != 0:
        raise ValueError(f"edge column {name!r} contains nulls — invalid input")
    arr = col.to_numpy(zero_copy_only=True)
    if arr.dtype != np.int64:
        arr = arr.astype(np.int64)  # integer widening is exact
    return arr


def _iter_edge_batches(path: Path):
    """Yield record batches of the connectivity feather without materializing
    it (same memory-safety pattern as ``flypong.connectome.preprocess``,
    PLAN §9)."""
    with pa.memory_map(str(path), "rb") as source:
        reader = ipc.open_file(source)
        for i in range(reader.num_record_batches):
            batch = reader.get_batch(i)
            n = batch.num_rows
            if n <= _MAX_BATCH_ROWS:
                yield batch
            else:
                for off in range(0, n, _MAX_BATCH_ROWS):
                    yield batch.slice(off, min(_MAX_BATCH_ROWS, n - off))


def _hex_node_tables(
    raw_dir: Path, body_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-node hex coordinates + anchor mask from the raw annotations.

    Returns ``(hex1, hex2, anchor_mask)`` — float64 arrays of length N with
    NaN where the annotation has no optic-lobe column, and a bool mask of
    hex-annotated L1/L2/L3 lamina anchors (the R1-R6 vote targets).
    """
    n = int(body_ids.shape[0])
    hex1_node = np.full(n, np.nan)
    hex2_node = np.full(n, np.nan)
    anchor_mask = np.zeros(n, dtype=bool)

    path = raw_dir / ANNOTATIONS_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"annotations file missing: {path} — Stage 2 raw data is required "
            "to infer photoreceptor columns (PLAN §17 Option A)"
        )
    table = feather.read_table(
        path, columns=["bodyId", "type", "assignedOlHex1", "assignedOlHex2"]
    )
    body = table["bodyId"].to_numpy()
    if body.dtype != np.int64:
        body = body.astype(np.int64)
    if int((body < 0).sum()):
        raise ValueError("negative bodyId in annotations — invalid input")
    types = np.asarray(table["type"].to_pylist(), dtype=object)
    hex1_all = table["assignedOlHex1"].to_numpy()  # nulls -> NaN (double)
    hex2_all = table["assignedOlHex2"].to_numpy()

    node, found = map_body_ids(body_ids, body)
    idx = node[found]
    hex1_node[idx] = hex1_all[found]
    hex2_node[idx] = hex2_all[found]
    has_hex = found & np.isfinite(hex1_all) & np.isfinite(hex2_all)
    is_anchor = np.fromiter(
        (t in R16_ANCHOR_TYPES for t in types), dtype=bool, count=len(types)
    )
    anchor_mask[node[has_hex]] = is_anchor[has_hex]
    return hex1_node, hex2_node, anchor_mask


def infer_column_votes(
    raw_dir: str | Path,
    metadata: pl.DataFrame,
) -> tuple[dict[int, tuple[float, float]], dict[int, float], dict[str, int]]:
    """Infer each photoreceptor's ommatidial column exactly the WING way.

    Streams the released connectivity feather and lets every contact vote:

    - R1-R6 contacts onto hex-annotated L1/L2/L3 anchors vote for the
      anchor's ``(assignedOlHex1, assignedOlHex2)`` (WING ``prepare.py``);
    - R8p/R8y contacts onto ANY hex-annotated retained target vote for the
      target's coordinates (WING ``visual.py``; contact-count weights are
      proportional to WING's ``abs(weight)`` votes).

    Only edges with both endpoints in the retained population participate
    (WING's compiled graph has the same node set). There is no
    minimum-synapse threshold here: WING's CSR keeps every released contact,
    so the vote must see them all.

    Returns
    -------
    (votes, confidence, stats)
        ``votes`` maps photoreceptor node_index -> modal ``(hex1, hex2)``;
        ``confidence`` maps node_index -> modal/total vote weight; ``stats``
        reports counters (photoreceptors, with_votes, edges_scanned, ...).
    """
    raw = Path(raw_dir)
    edges_path = raw / EDGES_FILENAME
    if not edges_path.is_file():
        raise FileNotFoundError(
            f"connectivity file missing: {edges_path} — Stage 2 raw data is "
            "required to infer photoreceptor columns (PLAN §17 Option A)"
        )

    body_ids = metadata["body_id"].to_numpy().astype(np.uint64)
    n = metadata.height
    kinds = np.asarray(metadata["type"].to_list(), dtype=object)
    photo_mask = np.zeros(n, dtype=bool)
    r16_mask = np.zeros(n, dtype=bool)
    for kind in PHOTORECEPTOR_KINDS:
        m = kinds == kind
        photo_mask |= m
        if kind == "R1-R6":
            r16_mask |= m

    hex1_node, hex2_node, anchor_mask = _hex_node_tables(raw_dir, body_ids)
    hex_any_mask = np.isfinite(hex1_node) & np.isfinite(hex2_node)

    # votes[node] = {(hex1, hex2): contact_count}
    votes: dict[int, dict[tuple[float, float], int]] = {}
    edges_scanned = 0
    vote_edges = 0
    for batch in _iter_edge_batches(edges_path):
        schema = batch.schema
        i_pre = schema.get_field_index("body_pre")
        i_post = schema.get_field_index("body_post")
        i_w = schema.get_field_index("weight")
        pre = _edge_column(batch, i_pre, "body_pre")
        post = _edge_column(batch, i_post, "body_post")
        weight = _edge_column(batch, i_w, "weight")
        edges_scanned += batch.num_rows

        idx_pre, ok_pre = map_body_ids(body_ids, pre)
        idx_post, ok_post = map_body_ids(body_ids, post)
        both = ok_pre & ok_post
        if not both.any():
            continue
        pre_i = idx_pre[both]
        post_i = idx_post[both]
        count = weight[both].astype(np.int64)

        sel = (r16_mask[pre_i] & anchor_mask[post_i]) | (
            (photo_mask & ~r16_mask)[pre_i] & hex_any_mask[post_i]
        )
        if not sel.any():
            continue
        vote_edges += int(sel.sum())
        for s, h1, h2, c in zip(
            pre_i[sel].tolist(),
            hex1_node[post_i[sel]].tolist(),
            hex2_node[post_i[sel]].tolist(),
            count[sel].tolist(),
        ):
            per_node = votes.setdefault(int(s), {})
            key = (float(h1), float(h2))
            per_node[key] = per_node.get(key, 0) + int(c)

    # Modal column per photoreceptor; deterministic tie-break
    # (count desc, then hex1/hex2 asc) — see module docstring.
    modal: dict[int, tuple[float, float]] = {}
    confidence: dict[int, float] = {}
    for node, per_node in votes.items():
        (h1, h2), best = min(
            per_node.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
        )
        total = sum(per_node.values())
        modal[node] = (h1, h2)
        confidence[node] = best / total if total else 0.0

    stats = {
        "edges_scanned": edges_scanned,
        "vote_edges": vote_edges,
        "photoreceptors": int(photo_mask.sum()),
        "photoreceptors_with_votes": len(modal),
    }
    return modal, confidence, stats


# ---------------------------------------------------------------------------
# Frozen map builder
# ---------------------------------------------------------------------------


def _as_metadata_frame(neuron_metadata: Any) -> pl.DataFrame:
    """Accept a path, polars DataFrame, or pyarrow Table of retained metadata."""
    if isinstance(neuron_metadata, (str, Path)):
        frame = pl.read_parquet(neuron_metadata)
    elif isinstance(neuron_metadata, pl.DataFrame):
        frame = neuron_metadata
    elif isinstance(neuron_metadata, pa.Table):
        frame = pl.from_arrow(neuron_metadata)
    else:
        raise TypeError(
            "neuron_metadata must be a parquet path, polars DataFrame, or "
            f"pyarrow Table, got {type(neuron_metadata).__name__}"
        )
    required = {"node_index", "body_id", "type", "root_side"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"neuron_metadata is missing columns: {sorted(missing)}")
    return frame


def _viewport_config() -> tuple[str, float, float, bool]:
    """Read the frozen Stage 4 viewport constants from ``config/vision.yaml``
    (falling back to the same frozen values if a key is absent)."""
    cfg = _config.load_yaml("vision")
    eye_axis = str(cfg.get("eye_axis", _FROZEN_EYE_AXIS))
    left_span = float(cfg.get("left_viewport_span", _FROZEN_LEFT_SPAN))
    right_offset = float(cfg.get("right_viewport_offset", _FROZEN_RIGHT_OFFSET))
    right_mirrored = bool(cfg.get("right_eye_mirrored", _FROZEN_RIGHT_MIRRORED))
    if eye_axis != _FROZEN_EYE_AXIS:
        raise NotImplementedError(
            f"eye_axis {eye_axis!r} is not implemented; the frozen mapping "
            f"uses {_FROZEN_EYE_AXIS!r} (WING axial embedding, PLAN §17)"
        )
    if not (0.0 < left_span <= 1.0) or not (0.0 <= right_offset < 1.0):
        raise ValueError("viewport constants out of range in config/vision.yaml")
    return eye_axis, left_span, right_offset, right_mirrored


def _axial_xy(hex1: np.ndarray, hex2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """WING's axial hex grid embedding: x = h1 - 0.5*h2, y = (sqrt(3)/2)*h2."""
    x = hex1 - 0.5 * hex2
    y = _SQRT3_2 * hex2
    return x, y


def build_visual_input_map(
    neuron_metadata: Any,
    out_path: str | Path,
    *,
    raw_dir: str | Path | None = None,
    column_votes: Mapping[int, tuple[float, float]] | None = None,
    vote_confidence: Mapping[int, float] | None = None,
    manifest_path: str | Path | None = None,
) -> dict:
    """Build and FREEZE the visual input map (PLAN §17 Option A).

    Identifies the photoreceptors (``R1-R6``, ``R8p``, ``R8y``) in the
    retained population, maps each to a panoramic visual-field coordinate via
    the WING-adapted rule (module docstring), and writes the frozen map
    parquet. The mapping is frozen before any Pong evaluation and never
    learned from Pong score (PLAN §17, §54).

    Parameters
    ----------
    neuron_metadata:
        Retained-neuron metadata (parquet path / polars / pyarrow) with
        ``node_index``, ``body_id``, ``type``, ``root_side``.
    out_path:
        Where to write ``visual_input_map.parquet``.
    raw_dir:
        Stage 2 raw directory (annotations + connectivity feathers). Used to
        infer columns when ``column_votes`` is not supplied. Defaults to
        ``<repo root>/data/raw``.
    column_votes:
        Precomputed ``{node_index: (hex1, hex2)}`` modal columns (tests with
        synthetic data). When given, no raw files are read.
    vote_confidence:
        Optional ``{node_index: confidence}`` matching ``column_votes``.
    manifest_path:
        When given (e.g. ``data/processed/graph_manifest.json``), append a
        ``visual_input_map`` pin (sha256 + row counts) without disturbing the
        other keys.

    Returns
    -------
    dict
        Coverage summary (counts per kind, unmapped reasons, confidence
        stats, output path, sha256).
    """
    out = Path(out_path)
    _, left_span, right_offset, right_mirrored = _viewport_config()

    meta = _as_metadata_frame(neuron_metadata)
    n_neurons = meta.height
    node_index = meta["node_index"].to_numpy().astype(np.int64)
    if n_neurons and (node_index.min() != 0 or node_index.max() != n_neurons - 1):
        raise ValueError("node_index must be exactly 0..N-1 (contiguous)")

    # Photoreceptor rows, sorted by node index (frozen map ordering).
    kinds_all = np.asarray(meta["type"].to_list(), dtype=object)
    is_photo = np.fromiter(
        (t in PHOTORECEPTOR_KINDS for t in kinds_all), dtype=bool, count=n_neurons
    )
    photo_idx = np.flatnonzero(is_photo)
    photo = meta.filter(pl.col("node_index").is_in(photo_idx.tolist())).sort(
        "node_index"
    )
    if photo.height != len(photo_idx):  # pragma: no cover
        raise AssertionError("photoreceptor row selection mismatch")

    p_node = photo["node_index"].to_numpy().astype(np.int64)
    p_body = photo["body_id"].to_numpy().astype(np.uint64)
    p_kind = np.asarray(photo["type"].to_list(), dtype=object)
    root_side = np.asarray(photo["root_side"].to_list(), dtype=object)
    # Eye side: rootSide (photoreceptors have a mostly-null somaSide); a
    # photoreceptor without L/R side cannot be placed in the visual field.
    p_eye = np.where(np.isin(root_side, ["L", "R"]), root_side, "")
    has_eye = p_eye != ""

    # 1. Column votes (WING rule).
    if column_votes is None:
        raw = raw_dir if raw_dir is not None else _config.repo_root() / "data" / "raw"
        votes, confidence, vote_stats = infer_column_votes(raw, meta)
    else:
        votes = {int(k): (float(v[0]), float(v[1])) for k, v in column_votes.items()}
        confidence = {
            int(k): float(v) for k, v in (vote_confidence or {}).items()
        }
        vote_stats = {
            "edges_scanned": 0,
            "vote_edges": 0,
            "photoreceptors": int(len(p_node)),
            "photoreceptors_with_votes": len(votes),
        }

    # 2. Geometry: axial embedding, per-eye R1-R6 bounds, WING viewport.
    hex1 = np.full(len(p_node), np.nan)
    hex2 = np.full(len(p_node), np.nan)
    conf = np.full(len(p_node), np.nan)
    for i, node in enumerate(p_node.tolist()):
        if node in votes:
            hex1[i], hex2[i] = votes[node]
            conf[i] = float(confidence.get(node, 0.0))

    vf_x = np.full(len(p_node), np.nan)
    vf_y = np.full(len(p_node), np.nan)
    reason = np.full(len(p_node), "no_column_votes", dtype=object)
    # Rows with a vote but no usable eye side cannot be placed (WING raises
    # "Unresolved eye side"; we record them as unmapped with the reason).
    no_eye = np.isfinite(hex1) & ~has_eye
    reason[no_eye] = "no_eye_side"
    voted = np.isfinite(hex1) & has_eye

    x, y = _axial_xy(hex1, hex2)
    for eye in ("L", "R"):
        # R1-R6 of this eye define the normalization bounds (WING prepare.py);
        # R8 reuses them (WING visual.py) so R8 never gets its own stretch.
        r16_of_eye = voted & (p_kind == "R1-R6") & (p_eye == eye)
        if not r16_of_eye.any():
            if (voted & (p_eye == eye)).any():
                reason[voted & (p_eye == eye)] = "no_r16_anchor_for_eye"
            continue
        x_e, y_e = x[r16_of_eye], y[r16_of_eye]
        lo_x, lo_y = float(x_e.min()), float(y_e.min())
        span_x = float(x_e.max() - x_e.min())
        span_y = float(y_e.max() - y_e.min())
        of_eye = voted & (p_eye == eye)
        zx = (x[of_eye] - lo_x) / span_x if span_x > 0 else np.full(
            int(of_eye.sum()), 0.5
        )
        zy = (y[of_eye] - lo_y) / span_y if span_y > 0 else np.full(
            int(of_eye.sum()), 0.5
        )
        zx = np.clip(zx, 0.0, 1.0)  # WING clips uv to [0, 1]
        zy = np.clip(zy, 0.0, 1.0)
        if eye == "L":
            u = left_span * zx
        else:
            u = (
                right_offset + left_span * (1.0 - zx)
                if right_mirrored
                else right_offset + left_span * zx
            )
        v = 1.0 - zy
        vf_x[of_eye] = 2.0 * u - 1.0
        vf_y[of_eye] = 2.0 * v - 1.0

    wired = np.isfinite(vf_x) & np.isfinite(vf_y)

    # 3. Assemble + write the frozen map.
    frame = pl.DataFrame(
        {
            "node_index": pl.Series(p_node.astype(np.uint32), dtype=pl.UInt32),
            "body_id": pl.Series(p_body, dtype=pl.UInt64),
            "kind": pl.Series(p_kind.astype(str), dtype=pl.Utf8),
            "eye": pl.Series(
                np.where(has_eye, p_eye, None), dtype=pl.Utf8
            ),
            "wired": pl.Series(wired, dtype=pl.Boolean),
            "vf_x": pl.Series(vf_x.astype(np.float32), dtype=pl.Float32),
            "vf_y": pl.Series(vf_y.astype(np.float32), dtype=pl.Float32),
            "hex1": pl.Series(hex1.astype(np.float32), dtype=pl.Float32),
            "hex2": pl.Series(hex2.astype(np.float32), dtype=pl.Float32),
            "confidence": pl.Series(conf.astype(np.float32), dtype=pl.Float32),
        },
        schema=visual_input_map_schema(),
    ).sort("node_index")
    if frame["node_index"].n_unique() != frame.height:  # pragma: no cover
        raise AssertionError("duplicate node_index in visual input map")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(out)

    # 4. Coverage summary.
    counts = {k: int((p_kind == k).sum()) for k in PHOTORECEPTOR_KINDS}
    wired_counts = {
        k: int((wired & (p_kind == k)).sum()) for k in PHOTORECEPTOR_KINDS
    }
    unmapped_reasons: dict[str, int] = {}
    for r in reason[~wired]:
        unmapped_reasons[str(r)] = unmapped_reasons.get(str(r), 0) + 1
    finite_conf = conf[wired & np.isfinite(conf)]
    summary = {
        "path": str(out),
        "rows": int(frame.height),
        "neurons_total": int(n_neurons),
        "photoreceptor_counts": counts,
        "wired_counts": wired_counts,
        "unmapped_counts": {k: counts[k] - wired_counts[k] for k in counts},
        "unmapped_reasons": unmapped_reasons,
        "confidence_median": float(np.median(finite_conf)) if finite_conf.size else None,
        "confidence_below_080": int((finite_conf < 0.8).sum()) if finite_conf.size else 0,
        "vote_stats": vote_stats,
        "sha256": _file_sha256(out),
    }

    lines = [
        f"visual_input_map: {frame.height} photoreceptors "
        + " / ".join(f"{k} {counts[k]}" for k in PHOTORECEPTOR_KINDS)
        + f" (retained neurons: {n_neurons})",
        "  wired: "
        + " / ".join(f"{k} {wired_counts[k]}" for k in PHOTORECEPTOR_KINDS)
        + f" (total {int(wired.sum())})",
        "  unmapped: "
        + (
            "; ".join(f"{r} {c}" for r, c in sorted(unmapped_reasons.items()))
            if unmapped_reasons
            else "none"
        ),
        "  confidence: median "
        f"{summary['confidence_median'] if summary['confidence_median'] is not None else float('nan'):.4f}"
        + f", below 0.8: {summary['confidence_below_080']}",
        f"  frozen map written: {out} (sha256 {summary['sha256']})",
    ]
    print("\n".join(lines))

    if manifest_path is not None:
        _pin_in_manifest(Path(manifest_path), summary)
    return summary


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pin_in_manifest(manifest_path: Path, summary: dict) -> None:
    """Append the ``visual_input_map`` pin to the graph manifest (Stage 4).

    Only adds/updates the single ``visual_input_map`` key; every other key is
    preserved byte-for-value.
    """
    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    manifest["visual_input_map"] = {
        "file": Path(summary["path"]).name,
        "sha256": summary["sha256"],
        "rows": summary["rows"],
        "wired": summary["wired_counts"],
        "photoreceptors": summary["photoreceptor_counts"],
        "driven_kinds": list(
            _config.load_yaml("vision").get("driven_kinds", ["R1-R6"])
        ),
        "mapping": "WING-adapted (PLAN §17 Option A); see flypong/vision/retina.py",
        "frozen": True,
    }
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")


# ---------------------------------------------------------------------------
# Frozen encoder
# ---------------------------------------------------------------------------


class Retina:
    """Frozen per-fly retinal encoder (PLAN §17/§18; Stage 5 polarity §52-D).

    Samples the egocentric image through the frozen visual input map, applies
    the per-fly input low-pass (``input_lowpass_ms``; dynamic state per
    instance, PLAN §7.3), and returns injected-current drives for the
    ``driven_kinds`` photoreceptors (V0/V1: R1-R6 only). Fully deterministic;
    holds no reference to Pong state.

    Encoder polarity (``config/vision.yaml`` ``target_polarity``):

    * ``bright_target`` — Stage 4 form: a bright Gaussian target on a black
      field; ``values = filtered_intensity * input_gain``.
    * ``dark_on_background`` — Stage 5 calibrated form: the target is a dark
      spot on tonic illumination; ``values = (background_drive −
      contrast_gain * filtered_intensity) * input_gain``. Rationale: every
      R1-R6 output is histaminergic (sign −1), so *removing* drive at the
      target disinhibits its downstream partners (see module docstring).

    A ``stimulus`` of ``None`` means the target is absent: ``bright_target``
    encodes zero drive everywhere; ``dark_on_background`` encodes uniform
    background illumination (``background_drive`` everywhere).

    The map arrays are copied on load and never mutated (graph-immutability
    discipline, PLAN §56.3). Call :meth:`reset` at the start of a new match
    (PLAN §37).
    """

    def __init__(
        self,
        map_source: str | Path,
        *,
        vision_config: Mapping[str, Any] | None = None,
        input_gain: float | None = None,
        driven_kinds: tuple[str, ...] | None = None,
    ):
        cfg = dict(vision_config) if vision_config is not None else _config.load_yaml(
            "vision"
        )
        self._width = int(cfg.get("image_width", 128))
        self._height = int(cfg.get("image_height", 64))
        self._sigma = float(cfg.get("target_sigma_px", 3.0))
        self._tau_ms = float(cfg.get("input_lowpass_ms", 30.0))
        if self._tau_ms <= 0.0:
            raise ValueError(f"input_lowpass_ms must be > 0, got {self._tau_ms}")
        if input_gain is None:
            input_gain = _config.load_config("brain").get("input_gain", 1.0)
        self.input_gain = float(input_gain)
        if driven_kinds is None:
            driven_kinds = tuple(cfg.get("driven_kinds", ["R1-R6"]))
        self.driven_kinds = tuple(str(k) for k in driven_kinds)

        # Stage 5 encoder polarity + tonic background (module docstring).
        # Defaults reproduce the Stage 4 bright-target encoder exactly, so a
        # config/vision.yaml without the Stage 5 keys behaves as before.
        self.target_polarity = str(cfg.get("target_polarity", "bright_target"))
        if self.target_polarity not in POLARITIES:
            raise ValueError(
                f"target_polarity must be one of {POLARITIES}, got "
                f"{self.target_polarity!r}"
            )
        self.background_drive = float(cfg.get("background_drive", 0.0))
        self.contrast_gain = float(cfg.get("contrast_gain", 0.0))
        if self.background_drive < 0.0:
            raise ValueError(
                f"background_drive must be >= 0, got {self.background_drive}"
            )
        if self.contrast_gain < 0.0:
            raise ValueError(
                f"contrast_gain must be >= 0, got {self.contrast_gain}"
            )
        if (
            self.target_polarity == "dark_on_background"
            and self.background_drive <= 0.0
        ):
            raise ValueError(
                "target_polarity 'dark_on_background' needs background_drive > 0 "
                "(the target is a dark spot ON tonic illumination)"
            )

        frame = pl.read_parquet(map_source)
        for col in ("node_index", "body_id", "kind", "wired", "vf_x"):
            if col not in frame.columns:
                raise ValueError(f"visual input map is missing column {col!r}")
        driven = frame.filter(
            pl.col("wired") & pl.col("kind").is_in(list(self.driven_kinds))
        ).sort("node_index")
        if driven.is_empty():
            raise ValueError(
                "visual input map has no wired rows for driven kinds "
                f"{self.driven_kinds}"
            )
        # Copies — the frozen map file is never referenced mutably.
        self.node_indices = (
            driven["node_index"].to_numpy().astype(np.uint32).copy()
        )
        self.vf_x = driven["vf_x"].to_numpy().astype(np.float32).copy()
        self.kinds = np.asarray(driven["kind"].to_list(), dtype=object)

        # Photoreceptor sample columns: vf_x in [-1, 1] -> pixel column.
        # Floor like WING's retinal_samples (``(uv * (w-1)).astype(int)``).
        fx = (self.vf_x.astype(np.float64) + 1.0) * 0.5 * (self._width - 1)
        self._sample_cols = np.clip(fx.astype(np.int64), 0, self._width - 1)
        band = SAMPLE_BAND_ROWS
        self._band_start = max(self._height // 2 - band // 2, 0)
        self._band_rows = min(band, self._height - self._band_start)

        # Per-fly dynamic state (PLAN §7.3): the low-pass filter memory.
        self._filter_state = np.zeros(len(self.node_indices), dtype=np.float32)

    # -- introspection -----------------------------------------------------

    @property
    def n_driven(self) -> int:
        """Number of driven photoreceptors."""
        return int(self.node_indices.shape[0])

    # -- encoding ----------------------------------------------------------

    def reset(self) -> None:
        """Zero the low-pass state (new match; PLAN §37)."""
        self._filter_state = np.zeros(len(self.node_indices), dtype=np.float32)

    def encode(
        self,
        stimulus: float | np.ndarray | None,
        mirrored: bool = False,
        dt_ms: float = OUTER_DT_MS,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode one outer tick of visual input.

        Parameters
        ----------
        stimulus:
            The normalized error ``e`` in [-1, 1] (an egocentric view is
            rendered with :func:`render_egocentric_view`), a ready-made
            ``(image_height, image_width)`` uint8 image, or ``None`` for a
            target-absent scene (see the class docstring for what each
            polarity encodes then).
        mirrored:
            Fly B's mirror (PLAN §35) — only meaningful when ``stimulus`` is
            an error. ``encode(-e, mirrored=True) == encode(e)`` exactly.
        dt_ms:
            Simulated time covered by this call (the outer tick, 20 ms per
            PLAN §14). Sets the low-pass factor ``exp(-dt_ms / tau)``.

        Returns
        -------
        (node_indices, values)
            ``node_indices`` uint32 positions into the retained population,
            ``values`` float32 injected currents (mV-equivalent units;
            ``config/brain.yaml`` ``input_drive_form``:
            ``injected_current``). Arrays are fresh copies; callers cannot
            mutate encoder state through them.
        """
        if stimulus is None:
            # Target absent: an all-black image (no target anywhere). The
            # polarity transform below turns this into zero drive
            # (bright_target) or uniform tonic illumination
            # (dark_on_background). The low-pass sees a constant zero image,
            # which is exactly the no-target steady state.
            image = np.zeros((self._height, self._width), dtype=np.uint8)
            return self.encode_image(image, dt_ms=dt_ms)
        if isinstance(stimulus, np.ndarray) and stimulus.ndim == 2:
            return self.encode_image(stimulus, dt_ms=dt_ms)
        image = render_egocentric_view(stimulus, mirrored=mirrored)
        return self.encode_image(image, dt_ms=dt_ms)

    def encode_image(
        self, image: np.ndarray, dt_ms: float = OUTER_DT_MS
    ) -> tuple[np.ndarray, np.ndarray]:
        """Low-level encoder: sample a rendered image through the frozen map."""
        img = np.asarray(image)
        if img.shape != (self._height, self._width):
            raise ValueError(
                f"image shape {img.shape} != expected "
                f"({self._height}, {self._width})"
            )
        if dt_ms <= 0.0:
            raise ValueError(f"dt_ms must be > 0, got {dt_ms}")

        band = img[self._band_start : self._band_start + self._band_rows, :]
        # Each photoreceptor samples its vf_x column in the center row band.
        raw = band[:, self._sample_cols].mean(axis=0).astype(np.float32) / np.float32(
            255.0
        )

        # PLAN §18 input low-pass: filtered = a*prev + (1-a)*current with
        # a = exp(-dt/tau) — exact for a first-order filter over dt.
        alpha = np.float32(math.exp(-float(dt_ms) / self._tau_ms))
        self._filter_state = alpha * self._filter_state + (np.float32(1.0) - alpha) * raw

        if self.target_polarity == "dark_on_background":
            # Stage 5 (§52-D): the target is a DARK spot on tonic illumination.
            # Bright pixels REMOVE drive; a target-absent image (all zeros)
            # leaves the uniform background_drive current. The histaminergic
            # (sign −1) photoreceptor output turns the resulting lower firing
            # rate at the spot into downstream disinhibition there.
            values = (
                self.background_drive - self.contrast_gain * self._filter_state
            ) * self.input_gain
        else:  # bright_target — Stage 4 frozen form, bit-identical to Stage 4
            values = self._filter_state * np.float32(self.input_gain)
        values = values.astype(np.float32)
        return self.node_indices.copy(), values
