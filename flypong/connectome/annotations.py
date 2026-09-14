"""Neuron annotations: retention, ID mapping, metadata, neurotransmitters.

Implements the Stage 2 neuron side of the preprocessing pipeline (PLAN §8
steps 4-6) and provides the exact-integer body-ID -> node-index mapping used
by the edge streaming step (PLAN §7.1; body IDs never pass through floats).

Retention rule (frozen from research; matches WING and flm exactly, see
``docs/data_sources.md``)::

    retained = superclass is not null and superclass != '' and status != 'Glia'

For MaleCNS v1.0 minconf-0.5 this yields **exactly 166,700 neurons**
(asserted, flm's count). Rows with a null ``status`` are retained.

Side resolution: ``somaSide`` is preferred, ``rootSide`` is the fallback
(photoreceptors have a null ``somaSide``; their side is not needed for the
visual input mapping — that uses assignedOlHex1/2 in Stage 4 — but both raw
columns inform the stored metadata anyway).

The neurotransmitter table is joined per body and missing/unknown values are
filled with the literal string ``"unknown"``; the *sign* policy itself lives
in ``config/brain.yaml`` and is applied during edge preprocessing (PLAN §10).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from flypong.logging_util import get_logger

__all__ = [
    "ANNOTATION_COLUMNS",
    "EXPECTED_RETAINED_COUNT",
    "NT_COLUMNS",
    "PHOTORECEPTOR_TYPES",
    "RETENTION_RULE",
    "RetainedAnnotations",
    "load_retained_annotations",
    "map_body_ids",
    "save_processed_annotations",
]

log = get_logger(__name__)

#: Columns read from the annotations feather (subset of 36; cast early, PLAN §9).
ANNOTATION_COLUMNS = (
    "bodyId",
    "type",
    "subclass",
    "class",
    "superclass",
    "somaSide",
    "rootSide",
    "status",
)

#: Columns read from the neurotransmitters feather.
NT_COLUMNS = ("body", "consensus_nt")

#: Filler for neurons without a consensus neurotransmitter prediction.
UNKNOWN_NT = "unknown"

#: Frozen retention rule (docs/data_sources.md; WING/flm-compatible).
RETENTION_RULE = (
    "superclass is not null and superclass != '' and status != 'Glia' "
    "(rows with null status are retained)"
)

#: flm/WING ground-truth retained-neuron count for MaleCNS v1.0 minconf-0.5.
EXPECTED_RETAINED_COUNT = 166_700

#: Photoreceptor type strings used by the retinotopic mapping (PLAN §17).
PHOTORECEPTOR_TYPES = ("R1-R6", "R8p", "R8y")

#: Metadata parquet column order (node_index first, PLAN §8 step 14).
METADATA_COLUMNS = (
    "node_index",
    "body_id",
    "type",
    "subclass",
    "class",
    "superclass",
    "side",
    "root_side",
    "status",
    "consensus_nt",
)


@dataclass
class RetainedAnnotations:
    """Retained neuron population plus joined neurotransmitters.

    Attributes
    ----------
    body_ids:
        Original MaleCNS body IDs, ``np.uint64``, sorted ascending, one per
        retained neuron. ``node_index = position in this array``.
    metadata:
        One row per retained neuron with ``METADATA_COLUMNS`` (polars;
        ``node_index`` UInt32, ``body_id`` UInt64).
    stats:
        Small measured summary (counts by superclass, photoreceptors,
        descending neurons, DNa02 body IDs, ...).
    """

    body_ids: np.ndarray
    metadata: pl.DataFrame
    stats: dict


def map_body_ids(
    body_ids_sorted: np.ndarray, query: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map raw MaleCNS body IDs to contiguous node indices (binary search).

    Parameters
    ----------
    body_ids_sorted:
        Sorted-ascending ``np.uint64`` array of retained body IDs.
    query:
        Integer array of body IDs to map (int64 from the raw files).

    Returns
    -------
    (node_index, found):
        ``node_index`` is an ``int64`` array of positions into
        ``body_ids_sorted`` (meaningful only where ``found``); ``found`` is a
        bool array marking IDs present in the retained population.

    Notes
    -----
    Both sides are compared as **uint64** end to end. numpy would silently
    promote a mixed int64/uint64 comparison to float64, which could corrupt
    IDs above 2**53, so queries are explicitly cast to uint64 after a
    non-negativity check (PLAN §7.1, §56.2: body IDs never pass through
    floats; ``np.searchsorted`` on equal uint64 dtypes stays integral).
    """
    ids = np.asarray(body_ids_sorted)
    if ids.dtype != np.uint64:
        raise TypeError(
            f"body_ids_sorted must be uint64, got {ids.dtype} "
            "(body IDs must never pass through floats — PLAN §7.1)"
        )
    q = np.asarray(query)
    if q.dtype == np.uint64:
        q = q  # already exact
    elif q.dtype in (np.int8, np.int16, np.int32, np.int64, np.intp):
        if q.size and int(q.min()) < 0:
            raise ValueError("negative body ID encountered — invalid input")
        q = q.astype(np.uint64)
    else:
        raise TypeError(
            f"query must be an integer dtype (no floats), got {q.dtype}"
        )

    position = np.searchsorted(ids, q)  # uint64 vs uint64: exact integer compare
    n = ids.shape[0]
    within = position < n
    safe = np.where(within, position, 0)
    found = within & (ids[safe] == q)
    return np.where(found, safe, -1).astype(np.int64), found


def _retention_filter() -> pl.Expr:
    """Polars expression implementing the frozen retention rule.

    ``status != "Glia"`` must keep rows with a *null* status (they are part
    of the 166,700), so the comparison is null-filled to True — a plain
    ``!=`` in polars yields null and would silently drop them.
    """
    return (
        pl.col("superclass").is_not_null()
        & (pl.col("superclass") != "")
        & pl.col("status").ne("Glia").fill_null(True)
    )


def _annotations_path(raw_dir: str | Path) -> Path:
    return Path(raw_dir) / "body-annotations-male-cns-v1.0-minconf-0.5.feather"


def _neurotransmitters_path(raw_dir: str | Path) -> Path:
    return Path(raw_dir) / "body-neurotransmitters-male-cns-v1.0.feather"


def load_retained_annotations(
    raw_dir: str | Path,
    expected_count: int | None = EXPECTED_RETAINED_COUNT,
) -> RetainedAnnotations:
    """Load annotations, apply the frozen retention rule, join NTs.

    Parameters
    ----------
    raw_dir:
        Directory holding the two raw feather files.
    expected_count:
        Assert the retained population has exactly this many neurons
        (default: the flm/WING ground truth 166,700 for MaleCNS v1.0).
        Pass a smaller number only for synthetic test fixtures.

    Returns
    -------
    RetainedAnnotations
        Sorted uint64 ``body_ids``, the metadata frame (``METADATA_COLUMNS``
        incl. joined ``consensus_nt`` and resolved ``side``), and measured
        stats.
    """
    ann_path = _annotations_path(raw_dir)
    nt_path = _neurotransmitters_path(raw_dir)
    for path in (ann_path, nt_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"raw file missing: {path} — run "
                f"`python -m flypong.connectome.download` first"
            )

    # polars reads a projection only: 8 of 36 columns, cast early (PLAN §9).
    ann = pl.read_ipc(ann_path, columns=list(ANNOTATION_COLUMNS))
    missing_cols = [c for c in ANNOTATION_COLUMNS if c not in ann.columns]
    if missing_cols:
        raise ValueError(
            f"annotations file {ann_path} is missing expected column(s): "
            f"{missing_cols}"
        )
    if ann["bodyId"].null_count() != 0:
        raise ValueError("annotations contain null bodyId — cannot map IDs")

    retained = ann.filter(_retention_filter())
    n = retained.height
    if expected_count is not None and n != expected_count:
        raise AssertionError(
            f"retention rule produced {n} neurons but {expected_count} were "
            f"expected (flm/WING ground truth for MaleCNS v1.0 "
            f"minconf-0.5). Verify the raw file's sha256 against the "
            f"registry and check that the frozen retention rule is "
            f"unchanged: {RETENTION_RULE}"
        )
    log.info("retained %d neurons by rule: %s", n, RETENTION_RULE)

    retained = retained.sort("bodyId")
    if retained["bodyId"].n_unique() != n:
        raise ValueError("duplicate bodyId in retained population — cannot map")
    if n and int(retained["bodyId"].min()) < 0:
        raise ValueError("negative bodyId in retained population")

    # Side resolution: prefer somaSide, fall back to rootSide.
    retained = retained.with_columns(
        pl.coalesce(pl.col("somaSide"), pl.col("rootSide")).alias("side")
    )

    # Neurotransmitter consensus per body (left join; fill "unknown").
    nt = pl.read_ipc(nt_path, columns=list(NT_COLUMNS))
    if nt["body"].null_count() != 0 or nt["body"].n_unique() != nt.height:
        raise ValueError("neurotransmitter table has null/duplicate body keys")
    retained = retained.join(nt, left_on="bodyId", right_on="body", how="left")
    retained = retained.with_columns(
        pl.col("consensus_nt").fill_null(UNKNOWN_NT).alias("consensus_nt")
    )
    if retained["consensus_nt"].null_count() != 0:  # pragma: no cover
        raise ValueError("consensus_nt still null after fill — join bug")

    # Contiguous node indices in sorted-bodyId order (PLAN §7.1).
    retained = retained.with_columns(
        pl.int_range(0, n, dtype=pl.UInt32).alias("node_index"),
        pl.col("bodyId").cast(pl.UInt64).alias("body_id"),
    ).rename({"rootSide": "root_side"})
    retained = retained.select(list(METADATA_COLUMNS))

    # uint64 view over the same int64 buffer: exact for positive IDs.
    body_ids = retained["body_id"].to_numpy()
    if body_ids.dtype != np.uint64:  # pragma: no cover
        raise TypeError(f"body_ids dtype is {body_ids.dtype}, expected uint64")

    stats = _measured_stats(retained)
    log.info(
        "annotations loaded: %d neurons, %d photoreceptors R1-R6/R8p/R8y, "
        "%d descending neurons",
        n,
        stats["photoreceptor_counts"]["R1-R6"],
        stats["n_descending_neurons"],
    )
    return RetainedAnnotations(body_ids=body_ids, metadata=retained, stats=stats)


def _measured_stats(meta: pl.DataFrame) -> dict:
    """Small measured summary of the retained population (never hard-coded)."""
    def counts(column: str) -> dict[str, int]:
        frame = meta[column].value_counts(sort=True)
        return {
            (key if key is not None else "None"): int(cnt)
            for key, cnt in zip(frame[column].to_list(), frame["count"].to_list())
        }

    photoreceptors = {
        ptype: int((meta["type"] == ptype).sum()) for ptype in PHOTORECEPTOR_TYPES
    }
    dna02 = meta.filter(pl.col("type") == "DNa02").select(["body_id", "side"])
    dna02_ids: dict[str, int | None] = {"left": None, "right": None}
    for row in dna02.iter_rows(named=True):
        if row["side"] == "L":
            dna02_ids["left"] = int(row["body_id"])
        elif row["side"] == "R":
            dna02_ids["right"] = int(row["body_id"])

    return {
        "n_retained": meta.height,
        "retention_rule": RETENTION_RULE,
        "superclass_counts": counts("superclass"),
        "photoreceptor_counts": photoreceptors,
        "n_descending_neurons": int(
            (meta["superclass"] == "descending_neuron").sum()
        ),
        "dna02_body_ids": dna02_ids,
        "consensus_nt_counts": counts("consensus_nt"),
        "side_counts": counts("side"),
    }


def save_processed_annotations(
    retained: RetainedAnnotations, processed_dir: str | Path
) -> dict[str, Path]:
    """Write ``body_ids.npy`` (uint64) and ``neuron_metadata.parquet``.

    Returns the written paths. The parquet stores ``node_index`` (UInt32),
    ``body_id`` (UInt64) and the annotation/NT columns in METADATA order.
    """
    processed = Path(processed_dir)
    processed.mkdir(parents=True, exist_ok=True)
    ids_path = processed / "body_ids.npy"
    meta_path = processed / "neuron_metadata.parquet"
    np.save(ids_path, retained.body_ids)
    retained.metadata.write_parquet(meta_path)
    log.info("wrote %s and %s", ids_path, meta_path)
    return {"body_ids": ids_path, "neuron_metadata": meta_path}


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    """CLI inspection helper (not used by the pipeline)."""
    import argparse
    import json

    parser = argparse.ArgumentParser(
        prog="annotations", description="Load and summarize MaleCNS annotations."
    )
    parser.add_argument("--raw-dir", default="data/raw")
    args = parser.parse_args(argv)
    retained = load_retained_annotations(args.raw_dir)
    print(json.dumps(retained.stats, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
