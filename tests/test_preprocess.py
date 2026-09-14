"""Stage 2 tests: annotations retention, ID mapping, CSR preprocessing (PLAN §56.1–56.2).

Synthetic fixtures only (no network, no real data): see ``tests/conftest.py``
for the tiny MaleCNS-shaped feather files and the expected counts.
"""

import json

import numpy as np
import polars as pl
import pytest

from conftest import (
    BIG_BODY_ID,
    TINY_EDGES_MIN1,
    TINY_EDGES_MIN5,
    TINY_NEURONS,
    TINY_SYN_MIN1,
    TINY_SYN_MIN5,
)
from flypong import config
from flypong.connectome import annotations as ann
from flypong.connectome import preprocess
from flypong.connectome.download import file_sha256


# ---------------------------------------------------------------------------
# annotations: retention rule, side resolution, NT join
# ---------------------------------------------------------------------------


def test_retention_rule_and_metadata(tiny_raw_dir):
    retained = ann.load_retained_annotations(tiny_raw_dir, expected_count=TINY_NEURONS)

    body_ids = retained.body_ids
    assert body_ids.dtype == np.uint64  # PLAN §7.1: uint64, never float
    assert np.all(np.diff(body_ids) > 0)  # sorted ascending, unique
    assert body_ids.tolist() == sorted(
        [10, 20, 30, 70, 80, BIG_BODY_ID]
    )

    meta = retained.metadata
    assert meta.columns == list(ann.METADATA_COLUMNS)
    assert meta["node_index"].dtype == pl.UInt32
    assert meta["body_id"].dtype == pl.UInt64
    assert meta.height == TINY_NEURONS
    # node_index is the row position in sorted-bodyId order.
    assert meta["node_index"].to_list() == list(range(TINY_NEURONS))

    # Side resolution: somaSide preferred, rootSide fallback.
    sides = dict(zip(meta["body_id"].to_list(), meta["side"].to_list()))
    assert sides[10] == "L"      # somaSide
    assert sides[20] == "R"      # somaSide
    assert sides[30] == "L"      # rootSide fallback (somaSide null)
    assert sides[BIG_BODY_ID] == "R"  # photoreceptor: rootSide fallback
    assert sides[70] is None     # neither column set
    assert "root_side" in meta.columns

    # NT join: bodies without a row become "unknown".
    nts = dict(zip(meta["body_id"].to_list(), meta["consensus_nt"].to_list()))
    assert nts[10] == "acetylcholine"
    assert nts[20] == "gaba"
    assert nts[30] == "glutamate"
    assert nts[BIG_BODY_ID] == "histamine"
    assert nts[70] == "unknown"
    assert nts[80] == "unknown"


def test_retention_stats(tiny_raw_dir):
    retained = ann.load_retained_annotations(tiny_raw_dir, expected_count=TINY_NEURONS)
    stats = retained.stats
    assert stats["n_retained"] == TINY_NEURONS
    assert stats["superclass_counts"] == {
        "ol_intrinsic": 2,
        "descending_neuron": 1,
        "cb_intrinsic": 1,
        "vnc_motor": 1,
        "ol_sensory": 1,
    }
    assert stats["photoreceptor_counts"] == {"R1-R6": 1, "R8p": 0, "R8y": 0}
    assert stats["n_descending_neurons"] == 1
    assert stats["dna02_body_ids"] == {"left": None, "right": None}
    assert stats["consensus_nt_counts"]["unknown"] == 2


def test_retention_count_assertion_message(tiny_raw_dir):
    with pytest.raises(AssertionError) as excinfo:
        ann.load_retained_annotations(tiny_raw_dir, expected_count=999)
    msg = str(excinfo.value)
    assert "retention rule produced 6 neurons" in msg
    assert "999 were expected" in msg
    assert "sha256" in msg  # points at verification, not a silent pass


def test_dropped_rows_are_exactly_the_rule(tiny_raw_dir):
    """Glia / null superclass / empty superclass rows are all dropped."""
    retained = ann.load_retained_annotations(tiny_raw_dir, expected_count=TINY_NEURONS)
    present = set(retained.body_ids.tolist())
    assert 40 not in present  # status == "Glia"
    assert 50 not in present  # superclass is null
    assert 60 not in present  # superclass == ""
    assert 70 in present      # null status is retained (matches real data)


# ---------------------------------------------------------------------------
# body_id -> node_index mapping (exact integer path, PLAN §56.2)
# ---------------------------------------------------------------------------


def test_map_body_ids_dtypes_and_exactness(tiny_raw_dir):
    retained = ann.load_retained_annotations(tiny_raw_dir, expected_count=TINY_NEURONS)
    ids = retained.body_ids

    idx, found = ann.map_body_ids(ids, np.array([10, 20, BIG_BODY_ID], dtype=np.int64))
    assert idx.dtype == np.int64
    assert found.dtype == np.bool_
    assert found.all()
    assert idx.tolist() == [0, 1, 5]  # BIG maps to the last sorted position

    idx2, found2 = ann.map_body_ids(ids, np.array([40, 50, 60, 999], dtype=np.int64))
    assert not found2.any()
    assert (idx2 == -1).all()


def test_body_id_above_2power53_survives_mapping(tiny_raw_dir):
    """2**53+1 is not float-representable; the mapping must stay exact."""
    assert float(BIG_BODY_ID) != BIG_BODY_ID  # sanity: float64 WOULD corrupt it
    retained = ann.load_retained_annotations(tiny_raw_dir, expected_count=TINY_NEURONS)
    ids = retained.body_ids
    node_index, found = ann.map_body_ids(ids, np.array([BIG_BODY_ID], dtype=np.uint64))
    assert found[0]
    recovered = int(ids[int(node_index[0])])
    assert recovered == BIG_BODY_ID
    assert recovered == 2**53 + 1


def test_map_body_ids_rejects_floats_and_negatives(tiny_raw_dir):
    retained = ann.load_retained_annotations(tiny_raw_dir, expected_count=TINY_NEURONS)
    with pytest.raises(TypeError, match="integer dtype"):
        ann.map_body_ids(retained.body_ids, np.array([10.0]))
    with pytest.raises(ValueError, match="negative"):
        ann.map_body_ids(retained.body_ids, np.array([-10], dtype=np.int64))
    with pytest.raises(TypeError, match="uint64"):
        ann.map_body_ids(retained.body_ids.astype(np.int64), np.array([10]))


# ---------------------------------------------------------------------------
# preprocessing: CSR build, filters, signs, magnitudes
# ---------------------------------------------------------------------------


def assert_csr_integrity(row_ptr, dest, weight, n, e):
    """PLAN §56.1 invariants."""
    assert row_ptr.dtype == np.uint64
    assert dest.dtype == np.uint32
    assert weight.dtype == np.float32
    assert row_ptr.shape == (n + 1,)
    assert row_ptr[0] == 0
    assert int(row_ptr[-1]) == e  # row_ptr[-1] == E
    assert np.all(np.diff(row_ptr) >= 0)  # monotonic
    assert dest.shape == (e,)
    assert weight.shape == (e,)
    if e:
        assert int(dest.min()) >= 0
        assert int(dest.max()) < n  # all destination indices < N
    assert np.all(np.isfinite(weight))  # no NaN, no inf


def test_preprocess_min1_counts_and_dtypes(tiny_raw_dir, tmp_path):
    processed = tmp_path / "processed"
    stats = preprocess.build_graph(
        tiny_raw_dir, processed, minimum_synapse_count=1, expected_neuron_count=TINY_NEURONS, log_every=0
    )
    assert stats["neuron_count"] == TINY_NEURONS
    assert stats["edge_count"] == TINY_EDGES_MIN1
    assert stats["sum_synapse_counts"] == TINY_SYN_MIN1

    row_ptr = np.load(processed / "graph_row_ptr.npy")
    dest = np.load(processed / "graph_dest.npy")
    weight = np.load(processed / "graph_weight.npy")
    body_ids = np.load(processed / "body_ids.npy")
    assert body_ids.dtype == np.uint64
    assert_csr_integrity(row_ptr, dest, weight, TINY_NEURONS, TINY_EDGES_MIN1)


def test_preprocess_signs_and_log1p_magnitudes(tiny_raw_dir, tmp_path):
    """Sign comes from the PRESYNAPTIC neuron's NT; magnitude is log1p."""
    processed = tmp_path / "processed"
    preprocess.build_graph(tiny_raw_dir, processed, minimum_synapse_count=1, expected_neuron_count=TINY_NEURONS, log_every=0)

    dest = np.load(processed / "graph_dest.npy")
    weight = np.load(processed / "graph_weight.npy")
    # Sorted-source layout (node idx: 10->0, 20->1, 30->2, 70->3, 80->4, BIG->5)
    assert dest.tolist() == [1, 2, 5, 0, 1, 3, 0]
    expected = np.array(
        [
            +np.log1p(3.0),   # 10(ACh)   -> 20
            +np.log1p(5.0),   # 10(ACh)   -> 30
            +np.log1p(4.0),   # 10(ACh)   -> BIG
            -np.log1p(7.0),   # 20(GABA)  -> 10
            -np.log1p(9.0),   # 30(Glu)   -> 20
            +np.log1p(2.0),   # 70(unknown fallback +1) -> 70 autapse
            -np.log1p(6.0),   # BIG(histamine) -> 10
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(weight, expected)  # exact float32 bits


def test_preprocess_min_synapse_filter(tiny_raw_dir, tmp_path):
    processed = tmp_path / "processed"
    stats = preprocess.build_graph(
        tiny_raw_dir, processed, minimum_synapse_count=5, expected_neuron_count=TINY_NEURONS, log_every=0
    )
    assert stats["edge_count"] == TINY_EDGES_MIN5
    assert stats["sum_synapse_counts"] == TINY_SYN_MIN5

    row_ptr = np.load(processed / "graph_row_ptr.npy")
    dest = np.load(processed / "graph_dest.npy")
    weight = np.load(processed / "graph_weight.npy")
    assert_csr_integrity(row_ptr, dest, weight, TINY_NEURONS, TINY_EDGES_MIN5)
    # (10->20, w3), (10->BIG, w4), (70->70, w2) dropped; the rest survive.
    assert dest.tolist() == [2, 0, 1, 0]
    np.testing.assert_array_equal(
        weight,
        np.array(
            [+np.log1p(5.0), -np.log1p(7.0), -np.log1p(9.0), -np.log1p(6.0)],
            dtype=np.float32,
        ),
    )


def test_unretained_endpoints_never_reach_the_graph(tiny_raw_dir, tmp_path):
    processed = tmp_path / "processed"
    preprocess.build_graph(tiny_raw_dir, processed, minimum_synapse_count=1, expected_neuron_count=TINY_NEURONS, log_every=0)
    body_ids = np.load(processed / "body_ids.npy")
    dest = np.load(processed / "graph_dest.npy")
    # No edge may reference a dropped body (40/50/60) or any unknown index.
    assert np.all(dest < body_ids.shape[0])
    assert 2**53 not in dest  # float-corrupted BIG ID would land at 2**53's slot


def test_metadata_parquet_written(tiny_raw_dir, tmp_path):
    processed = tmp_path / "processed"
    preprocess.build_graph(tiny_raw_dir, processed, minimum_synapse_count=1, expected_neuron_count=TINY_NEURONS, log_every=0)
    meta = pl.read_parquet(processed / "neuron_metadata.parquet")
    assert meta.columns == list(ann.METADATA_COLUMNS)
    assert meta["node_index"].dtype == pl.UInt32
    assert meta["body_id"].dtype == pl.UInt64
    assert meta.height == TINY_NEURONS
    assert meta["consensus_nt"].null_count() == 0


def test_manifest_fields_and_hashes(tiny_raw_dir, tmp_path):
    processed = tmp_path / "processed"
    stats = preprocess.build_graph(
        tiny_raw_dir, processed, minimum_synapse_count=5, expected_neuron_count=TINY_NEURONS, log_every=0
    )
    manifest = json.loads((processed / "graph_manifest.json").read_text())

    # PLAN §8 required fields.
    assert manifest["dataset"] == "MaleCNS v1.0"
    assert manifest["minimum_synapse_count"] == 5
    assert manifest["neuron_count"] == TINY_NEURONS == stats["neuron_count"]
    assert manifest["edge_count"] == TINY_EDGES_MIN5 == stats["edge_count"]
    assert manifest["dtype"] == {
        "row_ptr": "uint64",
        "destination": "uint32",
        "weight": "float32",
        "body_ids": "uint64",
    }
    # Task-added fields.
    assert manifest["weight_magnitude_policy"] == "log1p"
    assert manifest["transmitter_signs"] == config.load_yaml("brain")["transmitter_signs"]
    assert manifest["malecns_version"] == "v1.0"
    assert manifest["retention_rule"] == ann.RETENTION_RULE
    assert set(manifest["input_files"]) == {
        "annotations", "neurotransmitters", "connectome_weights"
    }
    assert manifest["peak_rss_mb"] > 0
    assert manifest["sum_synapse_counts"] == TINY_SYN_MIN5
    assert "created_at" in manifest

    # Raw hashes match the fixture files on disk.
    raw_hashes = manifest["raw_file_hashes"]
    for name in (
        "body-annotations-male-cns-v1.0-minconf-0.5.feather",
        "body-neurotransmitters-male-cns-v1.0.feather",
        "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
    ):
        assert raw_hashes[name] == file_sha256(tiny_raw_dir / name)

    # Processed hashes match the written arrays.
    for name in (
        "graph_row_ptr.npy",
        "graph_dest.npy",
        "graph_weight.npy",
        "body_ids.npy",
        "neuron_metadata.parquet",
    ):
        assert manifest["processed_file_hashes"][name] == file_sha256(processed / name)


def test_preprocess_determinism_byte_identical(tiny_raw_dir, tmp_path):
    """Same inputs -> byte-identical graph arrays (PLAN §56.1 spirit)."""
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    preprocess.build_graph(tiny_raw_dir, out_a, minimum_synapse_count=1, expected_neuron_count=TINY_NEURONS, log_every=0)
    preprocess.build_graph(tiny_raw_dir, out_b, minimum_synapse_count=1, expected_neuron_count=TINY_NEURONS, log_every=0)

    for name in (
        "graph_row_ptr.npy",
        "graph_dest.npy",
        "graph_weight.npy",
        "body_ids.npy",
        "neuron_metadata.parquet",
    ):
        assert file_sha256(out_a / name) == file_sha256(out_b / name), name

    # Manifest identical except for volatile provenance fields.
    ma = json.loads((out_a / "graph_manifest.json").read_text())
    mb = json.loads((out_b / "graph_manifest.json").read_text())
    for volatile in ("created_at", "peak_rss_mb"):
        ma.pop(volatile)
        mb.pop(volatile)
    assert ma == mb


def test_preprocess_rejects_bad_policy_and_threshold(tiny_raw_dir, tmp_path):
    with pytest.raises(ValueError, match=">= 1"):
        preprocess.build_graph(
            tiny_raw_dir, tmp_path, minimum_synapse_count=0, expected_neuron_count=TINY_NEURONS, log_every=0
        )
    with pytest.raises(NotImplementedError, match="log1p"):
        preprocess.build_graph(
            tiny_raw_dir,
            tmp_path / "p2",
            minimum_synapse_count=1,
            expected_neuron_count=TINY_NEURONS,
            weight_magnitude_policy="raw",
            log_every=0,
        )


def test_preprocess_rejects_non_integer_edge_schema(tiny_raw_dir, tmp_path):
    import pyarrow as pa
    import pyarrow.ipc as ipc

    raw = tmp_path / "raw_float"
    raw.mkdir()
    for name in (
        "body-annotations-male-cns-v1.0-minconf-0.5.feather",
        "body-neurotransmitters-male-cns-v1.0.feather",
    ):
        (raw / name).write_bytes((tiny_raw_dir / name).read_bytes())
    schema = pa.schema(
        [
            ("body_pre", pa.float64()),  # floats would corrupt body IDs
            ("body_post", pa.int64()),
            ("weight", pa.int64()),
        ]
    )
    with ipc.new_file(
        str(raw / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"), schema
    ) as writer:
        writer.write_batch(
            pa.RecordBatch.from_arrays(
                [pa.array([1.0]), pa.array([2]), pa.array([3])], schema=schema
            )
        )
    with pytest.raises(ValueError, match="non-integer"):
        preprocess.build_graph(
            raw, tmp_path / "p", minimum_synapse_count=1, expected_neuron_count=TINY_NEURONS, log_every=0
        )


def test_min1_ground_truth_constants_documented():
    """The acceptance constants exist and cite their source (task item 5)."""
    assert preprocess.EXPECTED_MIN1_NEURON_COUNT == 166_700
    assert preprocess.EXPECTED_MIN1_EDGE_COUNT == 25_582_938
    assert preprocess.EXPECTED_MIN1_SYNAPSE_SUM == 124_177_617
    assert "flm" in preprocess.GROUND_TRUTH_SOURCE
