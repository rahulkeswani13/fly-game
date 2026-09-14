"""Runtime loops: V0, V1, recorder, replay.

Master timestep (PLAN §14): outer control/game tick of 20 ms at 50 Hz; the
neural kernel advances enough internal 0.1 ms steps to cover each outer tick.
Simulation and rendering are strictly separated (PLAN §45); runs do not need
to be real time (PLAN §13).
"""
