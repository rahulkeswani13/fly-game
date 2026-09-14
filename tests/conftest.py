"""Pytest configuration: make the repository root importable and provide the
tiny synthetic MaleCNS fixtures shared by the Stage 2 tests.

The fixtures are deliberately small (9 annotation rows, 11 edges) but cover
every retention/dtype/sign rule the real pipeline enforces, including a body
ID above 2**53 that a float round-trip would corrupt (PLAN §56.2).
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

# A body ID that is NOT representable in float64: any float round-trip
# (2**53 + 1 -> 2**53) would silently corrupt it (PLAN §56.2).
BIG_BODY_ID = 2**53 + 1

# Retained bodies: 10, 20, 30, 70, 80, BIG_BODY_ID (sorted).
TINY_NEURONS = 6

# min1 kept edges: (10,20,3),(20,10,7),(10,30,5),(30,20,9),(10,BIG,4),
# (BIG,10,6),(70,70,2) -> synapse sum 3+7+5+9+4+6+2.
TINY_EDGES_MIN1 = 7
TINY_SYN_MIN1 = 36

# min5 kept edges: (20,10,7),(10,30,5),(30,20,9),(BIG,10,6).
TINY_EDGES_MIN5 = 4
TINY_SYN_MIN5 = 27

ANNOTATION_SCHEMA = {
    "bodyId": pl.Int64,
    "type": pl.Utf8,
    "subclass": pl.Utf8,
    "class": pl.Utf8,
    "superclass": pl.Utf8,
    "somaSide": pl.Utf8,
    "rootSide": pl.Utf8,
    "status": pl.Utf8,
}


def tiny_annotations_frame() -> pl.DataFrame:
    """9 rows: 6 retained + glia + null-superclass + empty-superclass drops."""
    return pl.DataFrame(
        {
            "bodyId": [10, 20, 30, 40, 50, 60, 70, BIG_BODY_ID, 80],
            "type": ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "R1-R6", "T8"],
            "subclass": [None, "xl", None, None, None, None, None, None, None],
            "class": [None, None, None, None, None, None, None, "visual", None],
            "superclass": [
                "ol_intrinsic",
                "descending_neuron",
                "cb_intrinsic",
                "ol_intrinsic",
                None,
                "",
                "vnc_motor",
                "ol_sensory",
                "ol_intrinsic",
            ],
            # body 30 exercises the rootSide fallback; 70/BIG have neither.
            "somaSide": ["L", "R", None, "L", "L", "L", None, None, "R"],
            "rootSide": [None, None, "L", None, None, None, None, "R", None],
            # body 70: null status must be RETAINED (matches the real data).
            "status": [
                "Traced",
                "Traced",
                "Traced",
                "Glia",
                "Orphan",
                "Traced",
                None,
                "Traced",
                "Traced",
            ],
        },
        schema=ANNOTATION_SCHEMA,
    )


def tiny_nt_frame() -> pl.DataFrame:
    """NT table missing bodies 70 and 80 -> they must become 'unknown'."""
    return pl.DataFrame(
        {
            "body": pl.Series([10, 20, 30, BIG_BODY_ID], dtype=pl.Int64),
            "consensus_nt": pl.Series(
                ["acetylcholine", "gaba", "glutamate", "histamine"], dtype=pl.Utf8
            ),
        }
    )


# (body_pre, body_post, weight) in file order; written as 3 record batches.
TINY_EDGES = [
    (10, 20, 3),
    (20, 10, 7),
    (10, 30, 5),
    (30, 20, 9),
    (10, 40, 100),   # post not retained -> dropped
    (40, 10, 100),   # pre not retained -> dropped
    (10, BIG_BODY_ID, 4),
    (BIG_BODY_ID, 10, 6),
    (70, 70, 2),     # autapse on a null-status retained neuron
    (60, 10, 8),     # pre dropped by empty-superclass rule
    (20, 50, 9),     # post dropped by null-superclass rule
]


def write_tiny_raw_fixtures(raw_dir: Path) -> Path:
    """Write the three raw feather files into ``raw_dir`` and return it."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    raw_dir.mkdir(parents=True, exist_ok=True)

    tiny_annotations_frame().write_ipc(
        raw_dir / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
    )
    tiny_nt_frame().write_ipc(
        raw_dir / "body-neurotransmitters-male-cns-v1.0.feather"
    )

    # Edges: multiple record batches so the streaming loop is exercised.
    schema = pa.schema(
        [
            ("body_pre", pa.int64()),
            ("body_post", pa.int64()),
            ("weight", pa.int64()),
        ]
    )
    path = raw_dir / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"
    with ipc.new_file(str(path), schema) as writer:
        for start in range(0, len(TINY_EDGES), 4):
            chunk = TINY_EDGES[start : start + 4]
            batch = pa.RecordBatch.from_arrays(
                [
                    pa.array([e[0] for e in chunk], type=pa.int64()),
                    pa.array([e[1] for e in chunk], type=pa.int64()),
                    pa.array([e[2] for e in chunk], type=pa.int64()),
                ],
                schema=schema,
            )
            writer.write_batch(batch)
    return raw_dir


@pytest.fixture
def tiny_raw_dir(tmp_path: Path) -> Path:
    """Raw directory with tiny synthetic annotations/NT/edges feather files."""
    return write_tiny_raw_fixtures(tmp_path / "raw")
