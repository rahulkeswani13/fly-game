"""Pong environment package.

Anti-cheating API boundary (PLAN §24): ``PongEnv`` knows nothing about
neurons, spikes, connectomes, or photoreceptors. It accepts only
``left_action`` / ``right_action`` in [-1, 1].
"""

from flypong.pong import physics
from flypong.pong.env import (
    LAST_EVENTS,
    PongEnv,
    PongState,
    PongV0,
    PongV1,
)

__all__ = [
    "physics",
    "LAST_EVENTS",
    "PongEnv",
    "PongState",
    "PongV0",
    "PongV1",
]
