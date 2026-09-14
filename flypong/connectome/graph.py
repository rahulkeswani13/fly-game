"""Minimal CSR-style connectome graph container (Stage 1 skeleton).

Storage layout (PLAN §7):

    row_ptr[N + 1]   uint32/uint64  — prefix offsets into dest/weight
    dest[E]          uint32         — destination node index
    weight[E]        float32        — signed edge weight
    body_ids[N]      uint64         — original MaleCNS body IDs

For presynaptic neuron ``i``: outgoing edges are
``dest[row_ptr[i]:row_ptr[i+1]]`` and ``weight[row_ptr[i]:row_ptr[i+1]]``.

Body IDs never pass through floating-point storage (PLAN §7.1); the simulator
operates on contiguous node indices ``0 .. N-1``.

Later stages will extend this class (immutability guarantees, memory-mapped
loading, provenance checks) without changing the storage format.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["ConnectomeGraph"]

#: Canonical processed-array filenames (PLAN §4).
ARRAY_FILES: dict[str, str] = {
    "row_ptr": "graph_row_ptr.npy",
    "dest": "graph_dest.npy",
    "weight": "graph_weight.npy",
    "body_ids": "body_ids.npy",
}


class ConnectomeGraph:
    """Immutable CSR-style outgoing connectivity graph over compact arrays.

    Attributes
    ----------
    row_ptr : np.ndarray
        Shape ``(N + 1,)`` — prefix offsets into ``dest``/``weight``.
    dest : np.ndarray
        Shape ``(E,)`` — destination node indices.
    weight : np.ndarray
        Shape ``(E,)`` — signed edge weights (sign per PLAN §10, magnitude
        per the frozen weight policy in ``config/graph.yaml``).
    body_ids : np.ndarray
        Shape ``(N,)`` — original MaleCNS body IDs (uint64, never float).
    """

    def __init__(
        self,
        row_ptr: np.ndarray,
        dest: np.ndarray,
        weight: np.ndarray,
        body_ids: np.ndarray,
    ):
        self.row_ptr = row_ptr
        self.dest = dest
        self.weight = weight
        self.body_ids = body_ids

    # -- size properties (PLAN §3.2: measure, never hard-code) ------------

    @property
    def n_neurons(self) -> int:
        """Number of retained neurons (N)."""
        return int(self.body_ids.shape[0])

    @property
    def n_edges(self) -> int:
        """Number of retained directed edges (E)."""
        return int(self.dest.shape[0])

    def memory_bytes(self) -> int:
        """Total numeric-array footprint in bytes (PLAN §49: measure, print)."""
        return int(
            self.row_ptr.nbytes
            + self.dest.nbytes
            + self.weight.nbytes
            + self.body_ids.nbytes
        )

    def describe(self) -> dict[str, object]:
        """Summary dict for startup memory statistics (PLAN §49)."""
        return {
            "n_neurons": self.n_neurons,
            "n_edges": self.n_edges,
            "memory_bytes": self.memory_bytes(),
            "dtypes": {
                "row_ptr": str(self.row_ptr.dtype),
                "dest": str(self.dest.dtype),
                "weight": str(self.weight.dtype),
                "body_ids": str(self.body_ids.dtype),
            },
        }

    # -- loading -----------------------------------------------------------

    @classmethod
    def load(cls, processed_dir: str | Path) -> "ConnectomeGraph":
        """Load the four compact arrays from ``processed_dir``.

        Raises
        ------
        FileNotFoundError
            Naming every missing array file, if any are absent.
        """
        processed = Path(processed_dir)
        missing = [fname for fname in ARRAY_FILES.values() if not (processed / fname).is_file()]
        if missing:
            raise FileNotFoundError(
                f"missing processed graph file(s) in {processed}: "
                + ", ".join(sorted(missing))
                + " — run scripts/prepare_data.py (Stage 2) to build them"
            )
        row_ptr = np.load(processed / ARRAY_FILES["row_ptr"])
        dest = np.load(processed / ARRAY_FILES["dest"])
        weight = np.load(processed / ARRAY_FILES["weight"])
        body_ids = np.load(processed / ARRAY_FILES["body_ids"])
        return cls(row_ptr=row_ptr, dest=dest, weight=weight, body_ids=body_ids)
