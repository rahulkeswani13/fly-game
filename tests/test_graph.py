"""Stage 2/3 tests: ConnectomeGraph loading over synthetic processed dirs.

Stage 2 scope: load works on a directory produced by ``preprocess.build_graph``
and ``memory_bytes()`` measures exactly the four array footprints (PLAN §49).
Graph immutability between brains arrives with the Stage 3 kernel (§56.3).
"""

import numpy as np
import pytest

from conftest import TINY_EDGES_MIN1, TINY_NEURONS
from flypong.connectome import preprocess
from flypong.connectome.graph import ConnectomeGraph


@pytest.fixture()
def tiny_processed_dir(tiny_raw_dir, tmp_path):
    processed = tmp_path / "processed"
    preprocess.build_graph(tiny_raw_dir, processed, minimum_synapse_count=1, expected_neuron_count=TINY_NEURONS, log_every=0)
    return processed


def test_load_from_processed_dir(tiny_processed_dir):
    graph = ConnectomeGraph.load(tiny_processed_dir)
    assert graph.n_neurons == TINY_NEURONS
    assert graph.n_edges == TINY_EDGES_MIN1
    assert graph.row_ptr.dtype == np.uint64
    assert graph.dest.dtype == np.uint32
    assert graph.weight.dtype == np.float32
    assert graph.body_ids.dtype == np.uint64
    # CSR invariants on the loaded arrays (PLAN §56.1).
    assert graph.row_ptr.shape == (TINY_NEURONS + 1,)
    assert int(graph.row_ptr[-1]) == TINY_EDGES_MIN1
    assert np.all(np.diff(graph.row_ptr) >= 0)
    assert np.all(graph.dest < TINY_NEURONS)
    assert np.all(np.isfinite(graph.weight))


def test_memory_bytes_counts_the_four_arrays(tiny_processed_dir):
    graph = ConnectomeGraph.load(tiny_processed_dir)
    expected = (
        graph.row_ptr.nbytes
        + graph.dest.nbytes
        + graph.weight.nbytes
        + graph.body_ids.nbytes
    )
    assert graph.memory_bytes() == expected
    assert graph.memory_bytes() > 0
    described = graph.describe()
    assert described["n_neurons"] == graph.n_neurons
    assert described["n_edges"] == graph.n_edges
    assert described["memory_bytes"] == expected
    assert described["dtypes"]["dest"] == "uint32"
    assert described["dtypes"]["weight"] == "float32"


def test_load_missing_files_error_lists_all(tiny_processed_dir, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError) as excinfo:
        ConnectomeGraph.load(empty)
    message = str(excinfo.value)
    for name in (
        "graph_row_ptr.npy",
        "graph_dest.npy",
        "graph_weight.npy",
        "body_ids.npy",
    ):
        assert name in message
