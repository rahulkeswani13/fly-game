"""Decoder output calibration without training (Stage 6; PLAN §22).

Screens bilateral descending-neuron candidates (DNa02 first) with fixed
left/center/right visual targets, scores signed lateralization, penalizes
center bias / low activity / inconsistency, then freezes: decoder neuron
IDs, center bias, response scale, smoothing (written to
``data/processed/decoder_neurons.json`` and ``config/decoder.yaml``).
Never reselected based on Pong score.

Skeleton only — implemented in Stage 6.
"""
