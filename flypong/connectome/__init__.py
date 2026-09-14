"""Connectome data handling: download, preprocessing, graph loading, annotations.

The runtime simulation (Stage 3+) must only ever touch the compact arrays
produced by preprocessing (PLAN §5, §7); raw connectivity tables are never
loaded during simulation.
"""
