"""Telemetry: memory statistics and bounded neural activity sampling.

Memory-relevant stats must be printed at startup, never guessed silently
(PLAN §49). Neural telemetry is bounded: sampled neurons only, never full
rasters of ~165k neurons (PLAN §31, §44).
"""
