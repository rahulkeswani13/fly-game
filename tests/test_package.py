"""Stage 1 tests: package imports and ConnectomeGraph loading."""

import numpy as np
import pytest


def test_import_flypong():
    import flypong

    assert flypong.__version__ == "0.1.0"


def test_connectome_graph_importable():
    from flypong.connectome.graph import ConnectomeGraph

    assert hasattr(ConnectomeGraph, "load")
    assert hasattr(ConnectomeGraph, "memory_bytes")


def test_load_raises_clear_error_on_empty_dir(tmp_path):
    from flypong.connectome.graph import ConnectomeGraph

    with pytest.raises(FileNotFoundError) as excinfo:
        ConnectomeGraph.load(tmp_path)
    message = str(excinfo.value)
    # Clear error: names the directory and every missing array file.
    assert str(tmp_path) in message
    assert "graph_row_ptr.npy" in message
    assert "graph_dest.npy" in message
    assert "graph_weight.npy" in message
    assert "body_ids.npy" in message


def test_load_roundtrip(tmp_path):
    from flypong.connectome.graph import ConnectomeGraph

    row_ptr = np.array([0, 2, 3], dtype=np.uint32)
    dest = np.array([1, 0, 1], dtype=np.uint32)
    weight = np.array([0.5, -1.0, 2.0], dtype=np.float32)
    body_ids = np.array([10_000, 20_000], dtype=np.uint64)
    np.save(tmp_path / "graph_row_ptr.npy", row_ptr)
    np.save(tmp_path / "graph_dest.npy", dest)
    np.save(tmp_path / "graph_weight.npy", weight)
    np.save(tmp_path / "body_ids.npy", body_ids)

    graph = ConnectomeGraph.load(tmp_path)
    assert graph.n_neurons == 2
    assert graph.n_edges == 3
    assert graph.memory_bytes() == (
        row_ptr.nbytes + dest.nbytes + weight.nbytes + body_ids.nbytes
    )
    # Body IDs stay integer (PLAN §7.1, §56.2).
    assert np.issubdtype(graph.body_ids.dtype, np.integer)
