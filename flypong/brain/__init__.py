"""Neural dynamics package: simulator, state, input drive, decoder.

Anti-cheating API boundary (PLAN §24): ``BrainState`` and the decoder know
nothing about Pong, score, ball coordinates, winning, or paddle geometry. The
decoder receives spike counts only.

Public API (Stage 3):

    from flypong.brain import BrainState, SteeringDecoder
    from flypong.brain.input import to_dense_current_from_config
"""

from flypong.brain.decoder import SteeringDecoder
from flypong.brain.input import (
    input_gain_from_config,
    to_dense_current,
    to_dense_current_from_config,
)
from flypong.brain.state import BrainState

__all__ = [
    "BrainState",
    "SteeringDecoder",
    "input_gain_from_config",
    "to_dense_current",
    "to_dense_current_from_config",
]
