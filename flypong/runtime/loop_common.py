"""Shared closed-loop helpers for the V0/V1 runtime loops (Stage 8/12).

This module implements the PLAN §14 outer tick order once, for both versions:

    1. Build each player's visual observation from the current Pong state.
    2. Convert the observation into visual-neuron drive (retinal encode).
    3. Advance each neural state through 20 ms of simulated time.
    4./5. Update the fixed output-rate traces and decode one signed action
       per player (both happen inside ``SteeringDecoder.update``).
    6. Advance Pong physics by the outer tick.
    7. Hand all telemetry values back to the caller (the run loop records).

Anti-cheating boundary (PLAN §24, §32.6): the ONLY place in the runtime that
reads game geometry is :func:`raw_egocentric_error`, which computes exactly
the two §16 error definitions::

    error_A =   ball_y - paddle_a_y          (Fly A, facing +x)
    error_B = -(ball_y - paddle_b_y)         (Fly B, facing -x; PLAN §16/§35)

Everything downstream (retina, brain, decoder) sees only the normalized
error / drive / spike counts; the env sees only actions. The
``tests/test_closed_loop.py`` AST test pins this: no other function in
``flypong/runtime`` may touch ``ball_*`` / ``paddle_*`` / trajectory state.

Sign conventions (frozen, documented ONCE here)
-----------------------------------------------
* ``ACTION_SIGN`` — the single runtime boundary constant mapping the decoder's
  signed output onto paddle velocity. ``SteeringDecoder.update`` returns
  positive when the RIGHT output population dominates ("steer right",
  ``flypong/brain/decoder.py``); ``PongEnv.step`` moves a paddle toward +y for
  a positive action. With ``ACTION_SIGN = +1.0`` right-population dominance
  drives the paddle toward +y, which reduces a positive raw error
  ``ball_y - paddle_y`` — so the closed loop is coherent when the frozen
  retinal map plus the Stage 6 decoder calibration make right-visual-field
  targets (e > 0) drive the right population. If calibration ever contradicts
  this, flip THIS constant only — never anything under ``flypong/brain/``.
* Fly B's mirror (PLAN §35) is the PAIR (§16 negation, ``mirrored=True``
  encode). Because ``render(-e, mirrored=True) == render(e)`` bitwise
  (``flypong/vision/observation.py``), Fly B's brain receives exactly the
  drive Fly A's pipeline would produce from the same geometry relative to
  B's own paddle, through the identical mapping and decoder.

Point pause (PLAN §37): after a scoring tick the env has already re-served;
the run loop then runs ``pause_ticks`` (default 10 = 200 ms) PAUSE ticks —
brains advance on a black visual field (drive decays to zero), decoders see
the resulting (decaying) spike counts, and ``env.pause_tick()`` holds the
freshly served ball frozen. Brains/decoders/retinas are NEVER reset between
points — only fresh construction at match start.

Recorded ``visual_target_*`` semantics: the normalized error passed to the
retina on active ticks; the sentinel ``0.0`` on blank ticks (pause or
blackout), where the retina is fed a black image instead of an error. The
``paused`` / ``blank`` extra tick columns recorded next to the §47 fields
make both cases unambiguous for replay/analysis.

All components are duck-typed so tests can inject fakes:

* brain:   ``advance(duration_ms, external_drive) -> int-like counts[N]``
* retina:  ``encode(stimulus, mirrored=False, dt_ms=20.0) -> (indices, values)``
  where ``stimulus`` is the normalized error (float) on active ticks and an
  ``(image_height, image_width)`` uint8 black image on blank ticks.
* decoder: ``update(spike_counts, dt_ms) -> float`` in [-1, 1]; optionally
  ``rate_left`` / ``rate_right`` (Hz) and ``left_indices`` / ``right_indices``.
* env:     ``state``, ``step(left_action, right_action=0.0, *, dt)``,
           ``pause_tick()``, ``done`` (the real :class:`flypong.pong.env.PongEnv`).
"""

from __future__ import annotations

import json
import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from flypong.config import load_yaml, repo_root
from flypong.pong.env import EVENT_MISS_LEFT, EVENT_MISS_RIGHT
from flypong.vision.observation import normalize_error

__all__ = [
    "ACTION_SIGN",
    "DEFAULT_PAUSE_TICKS",
    "MISS_EVENTS",
    "SAMPLED_SET_SIZE",
    "SAMPLED_SET_SEED",
    "MAX_SAMPLED_SET_NEURONS",
    "FlyBinding",
    "FlyTick",
    "TickParams",
    "TickResult",
    "RunResult",
    "raw_egocentric_error",
    "outer_tick",
    "run_outer_loop",
    "population_rates_hz",
    "black_image",
    "choose_visual_sample",
    "choose_descending_sample",
    "attach_sampled_sets",
    "make_recorder_hook",
    "build_run_config",
    "build_decoder_info",
    "summarize_env",
    "print_startup_block",
    "load_graph_manifest",
    "default_processed_dir",
]


# ---------------------------------------------------------------------------
# Frozen boundary constants
# ---------------------------------------------------------------------------

#: The ONE documented decoder-action -> paddle-velocity sign constant (see
#: module docstring). Positive decoder output = right population dominant =
#: paddle toward +y. Flip here only, never under flypong/brain/.
ACTION_SIGN = 1.0

#: §37 point pause length in outer ticks (10 x 20 ms = 200 ms of simulated
#: neural time on a black field). Runtime parameter, not a frozen YAML key.
DEFAULT_PAUSE_TICKS = 10

#: Env events that end a point and start the §37 pause. V0 only ever sees
#: ``miss_left`` (the right side is a wall); V1 sees both.
MISS_EVENTS = (EVENT_MISS_LEFT, EVENT_MISS_RIGHT)

#: Neurons per sampled-activity set (PLAN §44 bounded telemetry; V0/V1 log 16).
SAMPLED_SET_SIZE = 16

#: Fixed seed choosing WHICH neurons land in a sampled set. Only selects what
#: is logged — never tuned against anything (PLAN §54).
SAMPLED_SET_SEED = 42

#: Hard cap per sampled set (mirrors recorder.MAX_SAMPLED_NEURONS).
MAX_SAMPLED_SET_NEURONS = 64


def _require(mapping: Mapping[str, Any], key: str, source: str) -> Any:
    """Fetch a required frozen config key, failing loudly when absent."""
    try:
        value = mapping[key]
    except (KeyError, TypeError):
        raise ValueError(
            f"required frozen config key {key!r} is missing from {source} — "
            "do not add runtime defaults; restore the frozen config"
        ) from None
    if value is None:
        raise ValueError(
            f"required frozen config key {key!r} is null in {source} — "
            "do not add runtime defaults; restore the frozen config"
        )
    return value


# ---------------------------------------------------------------------------
# Run parameters and per-fly bindings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TickParams:
    """Frozen numbers one closed loop needs per outer tick.

    ``dt_s`` / ``dt_ms`` come from ``config/pong.yaml`` (``outer_dt_s``, PLAN
    §14); ``view_span`` / image dimensions from ``config/vision.yaml`` (PLAN
    §16/§18). ``pause_ticks`` and ``blackout`` are runtime run parameters (PLAN
    §37 / §33); ``action_sign`` is the documented boundary constant.
    """

    dt_s: float
    dt_ms: float
    view_span: float
    image_width: int
    image_height: int
    pause_ticks: int = DEFAULT_PAUSE_TICKS
    blackout: bool = False
    action_sign: float = ACTION_SIGN

    def __post_init__(self) -> None:
        if not self.dt_s > 0.0:
            raise ValueError(f"dt_s must be > 0, got {self.dt_s!r}")
        if not self.dt_ms > 0.0:
            raise ValueError(f"dt_ms must be > 0, got {self.dt_ms!r}")
        if not self.view_span > 0.0:
            raise ValueError(f"view_span must be > 0, got {self.view_span!r}")
        if self.image_width < 1 or self.image_height < 1:
            raise ValueError(
                f"image dimensions must be >= 1, got "
                f"{self.image_width}x{self.image_height}"
            )
        if self.pause_ticks < 0:
            raise ValueError(f"pause_ticks must be >= 0, got {self.pause_ticks}")

    @classmethod
    def from_config(
        cls,
        *,
        pong_cfg: Mapping[str, Any] | None = None,
        vision_cfg: Mapping[str, Any] | None = None,
        pause_ticks: int = DEFAULT_PAUSE_TICKS,
        blackout: bool = False,
        action_sign: float = ACTION_SIGN,
    ) -> "TickParams":
        """Build from the frozen ``config/pong.yaml`` + ``config/vision.yaml``."""
        pong = pong_cfg if pong_cfg is not None else load_yaml("pong")
        vision = vision_cfg if vision_cfg is not None else load_yaml("vision")
        dt_s = float(_require(pong, "outer_dt_s", "config/pong.yaml"))
        return cls(
            dt_s=dt_s,
            dt_ms=dt_s * 1000.0,
            view_span=float(_require(vision, "view_span", "config/vision.yaml")),
            image_width=int(_require(vision, "image_width", "config/vision.yaml")),
            image_height=int(_require(vision, "image_height", "config/vision.yaml")),
            pause_ticks=int(pause_ticks),
            blackout=bool(blackout),
            action_sign=float(action_sign),
        )


@dataclass
class FlyBinding:
    """One fly's neural loop components plus its view side.

    ``mirrored=True`` marks Fly B and drives BOTH halves of the §16/§35
    transform pair: the raw error is negated (:func:`raw_egocentric_error`)
    and the retina is called with ``mirrored=True``. The two always go
    together — that pairing is what makes Fly B's drive identical to Fly A's
    unmirrored drive for the same geometric situation (see module docstring).
    """

    side: str  # "a" or "b" — names the sampled-activity sets
    brain: Any
    retina: Any
    decoder: Any
    mirrored: bool = False


@dataclass(frozen=True)
class FlyTick:
    """One fly's telemetry for one outer tick (PLAN §14 step 7)."""

    action: float
    rates: tuple[float, float]
    visual_target: float
    spike_counts: np.ndarray  # valid during this tick's callback only
    blank_drive: bool


@dataclass(frozen=True)
class TickResult:
    """All telemetry values of one outer tick (§47 columns are derived from
    this plus the post-step Pong state)."""

    t: float
    state: Any  # PongState AFTER this tick (frozen state on pause ticks)
    flies: tuple[FlyTick, ...]
    paused: bool
    blank: bool

    @property
    def actions(self) -> tuple[float, ...]:
        return tuple(f.action for f in self.flies)

    @property
    def visual_targets(self) -> tuple[float, ...]:
        return tuple(f.visual_target for f in self.flies)


@dataclass(frozen=True)
class RunResult:
    """What :func:`flypong.runtime.v0.run_v0` / :func:`...v1.run_v1` return.

    ``summary`` carries the §31 counters; ``run_dir`` is set only when the
    run was recorded; ``env`` is the final environment (its paddles/ball are
    at the end-of-run state).
    """

    summary: dict[str, Any]
    run_dir: Path | None = None
    n_ticks: int = 0
    env: Any = None


# ---------------------------------------------------------------------------
# §16 error definitions — the ONLY geometry reads in the runtime
# ---------------------------------------------------------------------------


def raw_egocentric_error(state: Any, *, mirrored: bool) -> float:
    """Raw egocentric error for one fly (PLAN §16 — the two documented lines).

    This function is the single game-geometry read in the entire runtime
    (enforced by an AST test in tests/test_closed_loop.py):

        error_A =   ball_y - paddle_a_y     (mirrored=False)
        error_B = -(ball_y - paddle_b_y)    (mirrored=True; PLAN §16/§35)
    """
    if mirrored:
        return -(state.ball_y - state.paddle_b_y)
    return state.ball_y - state.paddle_a_y


def black_image(params: TickParams) -> np.ndarray:
    """The blank visual stimulus (PLAN §33 blackout / §37 pause): a black
    ``(image_height, image_width)`` uint8 image; the retina's low-pass then
    decays the drive to zero."""
    return np.zeros((params.image_height, params.image_width), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Output rates for the §47 fields
# ---------------------------------------------------------------------------


def _instantaneous_population_rate(
    counts: np.ndarray, indices: np.ndarray, dt_ms: float
) -> float:
    """Mean per-neuron firing rate over a population for this tick, in Hz.

    Same formula as ``SteeringDecoder._instantaneous_rate``: total spikes in
    the population * (1000 / dt_ms), divided by the population size.
    """
    if indices.size == 0:
        return 0.0
    if int(indices.max()) >= counts.shape[0]:
        raise ValueError(
            f"decoder population index {int(indices.max())} out of range for "
            f"spike_counts of length {counts.shape[0]}"
        )
    return float(counts[indices].sum()) * (1000.0 / dt_ms) / float(indices.size)


def population_rates_hz(
    spike_counts: np.ndarray, decoder: Any, dt_ms: float
) -> tuple[float, float]:
    """Per-fly ``(left_rate, right_rate)`` in Hz for the §47 fields.

    Prefers the decoder's own smoothed §23 rate traces — the ``rate_left`` /
    ``rate_right`` properties of :class:`~flypong.brain.decoder.SteeringDecoder`
    — because those are the exact values that produced this tick's action
    (PLAN §14 step 4, "update fixed output rate traces", happens inside
    ``decoder.update``). When a decoder does not expose the traces but does
    expose ``left_indices`` / ``right_indices``, fall back to the per-tick
    population mean rate over the tick (same computation as the decoder's
    instantaneous rate; see :func:`_instantaneous_population_rate`). Decoders
    exposing neither yield ``(0.0, 0.0)``.
    """
    rate_left = getattr(decoder, "rate_left", None)
    rate_right = getattr(decoder, "rate_right", None)
    if isinstance(rate_left, numbers.Real) and isinstance(rate_right, numbers.Real):
        return (float(rate_left), float(rate_right))
    left = getattr(decoder, "left_indices", None)
    right = getattr(decoder, "right_indices", None)
    if left is not None and right is not None:
        counts = np.asarray(spike_counts)
        return (
            _instantaneous_population_rate(
                counts, np.asarray(left, dtype=np.int64).ravel(), dt_ms
            ),
            _instantaneous_population_rate(
                counts, np.asarray(right, dtype=np.int64).ravel(), dt_ms
            ),
        )
    return (0.0, 0.0)


# ---------------------------------------------------------------------------
# The PLAN §14 outer tick (shared by V0 and V1)
# ---------------------------------------------------------------------------


def outer_tick(
    env: Any,
    flies: Sequence[FlyBinding],
    params: TickParams,
    *,
    t: float,
    paused: bool = False,
) -> TickResult:
    """Advance env + brains + decoders one outer tick in the §14 order.

    Parameters
    ----------
    env:
        The Pong environment (real or duck-typed; see module docstring).
    flies:
        One :class:`FlyBinding` (V0) or two (V1); observations for ALL flies
        are built from the same pre-step state (§14 step 1).
    params:
        :class:`TickParams` for this run.
    t:
        Simulated time (s) label for this tick — ``tick_index * dt_s`` from
        the run loop. The loop clock advances every tick INCLUDING pause
        ticks (the brains really do advance); ``env.time`` does not, because
        ``env.pause_tick()`` holds the freshly served ball (PLAN §37).
    paused:
        True on §37 point-pause ticks: the visual drive is blank, the brains
        still advance (so state decays naturally), the decoders still see
        spike counts, and ``env.pause_tick()`` replaces ``env.step``.

    Returns
    -------
    TickResult
        Actions, output rates, visual targets, spike counts, and the
        post-step Pong state.
    """
    blank = bool(paused or params.blackout)
    state0 = env.state  # §14 step 1: observations from the CURRENT state
    blank_stimulus = black_image(params) if blank else None

    fly_ticks: list[FlyTick] = []
    for fly in flies:
        if blank:
            # §33 blackout / §37 pause: feed a black image, record no target.
            stimulus: Any = blank_stimulus
            target = 0.0
        else:
            raw = raw_egocentric_error(state0, mirrored=fly.mirrored)  # §16
            target = normalize_error(raw, params.view_span)  # clip(raw/span)
            stimulus = target
        # §14 step 2: observation -> visual-neuron drive (injected currents).
        indices, values = fly.retina.encode(
            stimulus, mirrored=fly.mirrored, dt_ms=params.dt_ms
        )
        # §14 step 3: advance the neural state through one outer tick.
        counts = fly.brain.advance(
            duration_ms=params.dt_ms, external_drive=(indices, values)
        )
        # §14 steps 4-5: rate traces + one signed action (spike counts ONLY).
        decoded = float(fly.decoder.update(counts, params.dt_ms))
        action = float(np.clip(params.action_sign * decoded, -1.0, 1.0))
        rates = population_rates_hz(counts, fly.decoder, params.dt_ms)
        fly_ticks.append(
            FlyTick(
                action=action,
                rates=rates,
                visual_target=float(target),
                spike_counts=counts,
                blank_drive=blank,
            )
        )

    if paused:
        # §37: hold the freshly served ball; no env time advance.
        env.pause_tick()
        state1 = env.state
    elif len(fly_ticks) == 1:
        state1 = env.step(left_action=fly_ticks[0].action, dt=params.dt_s)
    else:
        state1 = env.step(
            left_action=fly_ticks[0].action,
            right_action=fly_ticks[1].action,
            dt=params.dt_s,
        )

    return TickResult(
        t=float(t),
        state=state1,
        flies=tuple(fly_ticks),
        paused=bool(paused),
        blank=blank,
    )


def run_outer_loop(
    env: Any,
    flies: Sequence[FlyBinding],
    params: TickParams,
    *,
    n_ticks: int | None = None,
    on_tick: Callable[[TickResult], None] | None = None,
) -> int:
    """Run the §14 loop until ``n_ticks`` or ``env.done`` (whichever first).

    ``n_ticks=None`` runs until the match ends (V1 semantics — the env must
    therefore be able to finish; V0 always passes a tick budget). Owns the
    §37 pause state machine: a scoring tick schedules ``params.pause_ticks``
    pause ticks, during which the env is not stepped. Returns the number of
    ticks executed.
    """
    pause_remaining = 0
    ticks_done = 0
    tick_index = 0
    while n_ticks is None or ticks_done < n_ticks:
        if env.done:
            break
        tick_index += 1
        t = tick_index * params.dt_s
        if pause_remaining > 0:
            result = outer_tick(env, flies, params, t=t, paused=True)
            pause_remaining -= 1
        else:
            result = outer_tick(env, flies, params, t=t)
            if result.state.last_event in MISS_EVENTS:
                pause_remaining = params.pause_ticks
        if on_tick is not None:
            on_tick(result)
        ticks_done += 1
    return ticks_done


# ---------------------------------------------------------------------------
# Bounded sampled-activity sets (PLAN §44)
# ---------------------------------------------------------------------------


def choose_visual_sample(
    retina: Any,
    k: int = SAMPLED_SET_SIZE,
    seed: int = SAMPLED_SET_SEED,
) -> np.ndarray | None:
    """Sample <= k driven photoreceptors (R1-R6) for the ``visual_*`` set.

    Uses the retina's ``node_indices`` (the frozen driven population) and a
    fixed seed, so the logged subset is deterministic and independent of the
    run seeds. Returns None when the retina exposes no driven indices.
    """
    node_indices = getattr(retina, "node_indices", None)
    if node_indices is None:
        return None
    driven = np.asarray(node_indices, dtype=np.int64).ravel()
    if driven.size == 0:
        return None
    if driven.size <= k:
        return np.unique(driven)
    rng = np.random.default_rng(seed)
    return np.unique(rng.choice(driven, size=k, replace=False))


def choose_descending_sample(
    decoder: Any,
    *,
    graph: Any | None = None,
    k: int = SAMPLED_SET_SIZE,
    seed: int = SAMPLED_SET_SEED,
) -> np.ndarray | None:
    """Sample <= k descending-readout neurons for the ``descending_*`` set.

    With a calibrated decoder (Stage 6 JSON), its left/right populations are
    used directly, padded with their out-neighbors in the shared graph
    (read-only CSR slice) up to the cap. Without population indices, a seeded
    uniform sample over the retained population is logged instead. Capped at
    :data:`MAX_SAMPLED_SET_NEURONS` (<= 64 per set, PLAN §44).
    """
    left = getattr(decoder, "left_indices", None)
    right = getattr(decoder, "right_indices", None)
    if left is not None and right is not None:
        left = np.asarray(left, dtype=np.int64).ravel()
        right = np.asarray(right, dtype=np.int64).ravel()
        if left.size and right.size:
            nodes = np.unique(np.concatenate([left, right]))
            if graph is not None and nodes.size < MAX_SAMPLED_SET_NEURONS:
                row_ptr = np.asarray(graph.row_ptr, dtype=np.int64)
                dest = np.asarray(graph.dest)
                pieces = [
                    dest[row_ptr[node] : row_ptr[node + 1]] for node in nodes
                ]
                pieces = [p for p in pieces if p.size]
                if pieces:
                    neighbors = np.unique(np.concatenate(pieces))
                    nodes = np.unique(np.concatenate([nodes, neighbors]))
            return nodes[:MAX_SAMPLED_SET_NEURONS]
    if graph is not None:
        n = int(graph.n_neurons)
        rng = np.random.default_rng(seed + 1)
        return np.sort(rng.choice(n, size=min(k, n), replace=False)).astype(
            np.int64
        )
    return None


def attach_sampled_sets(
    recorder: Any, flies: Sequence[FlyBinding], *, graph: Any | None = None
) -> list[tuple[str, int, np.ndarray]]:
    """Attach ``visual_<side>`` / ``descending_<side>`` sets to a recorder.

    Returns ``(set_name, fly_index, node_indices)`` triples the recorder hook
    uses to append one activity row per tick. Sets without a resolvable node
    sample are skipped (nothing is logged for them).
    """
    attached: list[tuple[str, int, np.ndarray]] = []
    for i, fly in enumerate(flies):
        visual = choose_visual_sample(fly.retina)
        if visual is not None:
            name = f"visual_{fly.side}"
            recorder.attach_sampled_activity(name, visual)
            attached.append((name, i, visual))
        descending = choose_descending_sample(fly.decoder, graph=graph)
        if descending is not None:
            name = f"descending_{fly.side}"
            recorder.attach_sampled_activity(name, descending)
            attached.append((name, i, descending))
    return attached


def make_recorder_hook(
    recorder: Any,
    *,
    n_flies: int,
    activity_sets: Sequence[tuple[str, int, np.ndarray]] = (),
) -> Callable[[TickResult], None]:
    """Build the per-tick recording callback (PLAN §47 compact fields).

    V0 (one fly) records the B columns as neutral zeros — the right side is a
    wall (PLAN §29). Every tick also records the ``paused`` / ``blank`` extra
    float columns (1.0 when the tick was a §37 pause tick / had a blanked
    visual drive, else 0.0).
    """

    def hook(result: TickResult) -> None:
        per = result.flies
        fly_a = per[0] if len(per) > 0 else None
        fly_b = per[1] if len(per) > 1 else None
        recorder.append(
            t=result.t,
            state=result.state,
            action_a=fly_a.action if fly_a else 0.0,
            action_b=fly_b.action if fly_b else 0.0,
            rates_a=fly_a.rates if fly_a else (0.0, 0.0),
            rates_b=fly_b.rates if fly_b else (0.0, 0.0),
            visual_target_a=fly_a.visual_target if fly_a else 0.0,
            visual_target_b=fly_b.visual_target if fly_b else 0.0,
            extra={
                "paused": 1.0 if result.paused else 0.0,
                "blank": 1.0 if result.blank else 0.0,
            },
        )
        for name, fly_index, indices in activity_sets:
            counts = np.asarray(per[fly_index].spike_counts)[indices]
            recorder.append_activity(name, counts)

    return hook


# ---------------------------------------------------------------------------
# Run configuration, summaries, startup block (PLAN §46, §31, §60)
# ---------------------------------------------------------------------------


def build_run_config(
    *,
    pong_cfg: Mapping[str, Any],
    runtime_extra: Mapping[str, Any] | None = None,
    mirror_fly_b: bool = True,
) -> dict[str, Any]:
    """The frozen config payload stored in a run's ``config.json`` (§46).

    ``mirror_fly_b`` sits at the top level because the replay reads
    ``run.mirror_fly_b`` to re-render Fly B's exact injected eye view.
    """
    return {
        "graph": load_yaml("graph"),
        "brain": load_yaml("brain"),
        "vision": load_yaml("vision"),
        "decoder": load_yaml("decoder"),
        "pong": dict(pong_cfg),
        "runtime": {"action_sign": ACTION_SIGN, **(dict(runtime_extra) if runtime_extra else {})},
        "mirror_fly_b": bool(mirror_fly_b),
    }


def build_decoder_info(decoder: Any) -> dict[str, Any] | None:
    """Describe a decoder for config.json / the startup block (§46, §60).

    Uses ``to_dict()`` (the ``decoder_neurons.json`` schema) when available;
    ``None`` means "no decoder loaded" — the startup block prints the pending
    Stage 6 placeholder lines.
    """
    if decoder is None:
        return None
    info: dict[str, Any] = {"type": type(decoder).__name__}
    to_dict = getattr(decoder, "to_dict", None)
    if callable(to_dict):
        try:
            info.update(dict(to_dict()))
        except Exception:  # noqa: BLE001 — description must never fail a run
            pass
    return info


def summarize_env(
    env: Any,
    *,
    n_ticks: int,
    duration_s: float,
    version_label: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact §31 counters for the run summary (recorder or no-record runs)."""
    payload: dict[str, Any] = {
        "version_label": version_label,
        "simulated_duration_s": float(duration_s),
        "outer_ticks": int(n_ticks),
        "score_a": int(env.score_a),
        "score_b": int(env.score_b),
        "hit_count": int(env.hit_count),
        "miss_count": int(env.miss_count),
        "serve_count": int(env.serve_count),
        "done": bool(env.done),
    }
    if extra:
        payload.update(dict(extra))
    return payload


def default_processed_dir() -> Path:
    """The canonical processed-data directory (``<repo>/data/processed``)."""
    return repo_root() / "data" / "processed"


def load_graph_manifest(path: str | Path | None = None) -> dict[str, Any] | None:
    """Load ``graph_manifest.json`` for the §60 dataset lines (None if absent)."""
    manifest_path = (
        Path(path)
        if path is not None
        else default_processed_dir() / "graph_manifest.json"
    )
    if not manifest_path.is_file():
        return None
    try:
        with manifest_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _fmt_mb(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "n/a"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _process_rss_mb() -> str:
    try:
        import psutil

        return _fmt_mb(int(psutil.Process().memory_info().rss))
    except Exception:  # noqa: BLE001 — psutil optional
        try:
            import resource

            maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # macOS reports bytes, Linux reports KiB.
            import sys as _sys

            scale = 1 if _sys.platform == "darwin" else 1024
            return _fmt_mb(int(maxrss) * scale)
        except Exception:  # noqa: BLE001
            return "n/a"


def _fmt_ids(values: Any) -> str:
    if values is None:
        return "n/a"
    seq = list(values)
    if not seq:
        return "[]"
    if len(seq) <= 12:
        return "[" + ", ".join(str(int(v)) for v in seq) + "]"
    head = ", ".join(str(int(v)) for v in seq[:12])
    return f"[{head}, ...] (+{len(seq) - 12} more)"


def print_startup_block(
    *,
    version_label: str,
    graph: Any,
    brains: Sequence[Any],
    seeds: Mapping[str, Any],
    decoder: Any | None = None,
    manifest: Mapping[str, Any] | None = None,
    print_fn: Callable[..., None] = print,
) -> str:
    """Print (and return) the §60-style startup block.

    ``decoder=None`` prints the "pending Stage 6" placeholder lines — the
    shape tests see before ``data/processed/decoder_neurons.json`` exists.
    """
    described = graph.describe() if hasattr(graph, "describe") else None
    mem = graph.memory_bytes() if hasattr(graph, "memory_bytes") else None

    malecns = "unknown"
    min_synapses = "unknown"
    if manifest:
        malecns = str(
            manifest.get("malecns_version") or manifest.get("dataset") or "unknown"
        )
        if manifest.get("minimum_synapse_count") is not None:
            min_synapses = str(manifest["minimum_synapse_count"])

    lines: list[str] = ["Fly Pong", "", "Dataset", "-------"]
    lines.append(f"MaleCNS:          {malecns}")
    if described is not None:
        lines.append(f"Neurons retained: {int(described['n_neurons']):,}")
        lines.append(f"Edges retained:   {int(described['n_edges']):,}")
    else:
        lines.append("Neurons retained: n/a")
        lines.append("Edges retained:   n/a")
    lines.append(f"Min synapses:     {min_synapses}")

    lines += ["", "Memory", "------"]
    lines.append(f"Graph arrays:     {_fmt_mb(mem)}")
    for i, brain in enumerate(brains):
        state_bytes = (
            brain.state_memory_bytes()
            if hasattr(brain, "state_memory_bytes")
            else None
        )
        lines.append(f"Brain {chr(ord('A') + i)} state:     {_fmt_mb(state_bytes)}")
    lines.append(f"Process RSS:      {_process_rss_mb()}")

    lines += ["", "Decoder", "-------"]
    info = build_decoder_info(decoder)
    if info is None:
        pending = "pending Stage 6 (scripts/calibrate_decoder.py)"
        lines += [
            f"Type/population:  {pending}",
            f"Left IDs:         {pending}",
            f"Right IDs:        {pending}",
            f"Smoothing:        {pending}",
            f"Center bias:      {pending}",
            f"Scale:            {pending}",
        ]
    else:
        lines.append(
            f"Type/population:  bilateral rate decoder ({info.get('type', 'SteeringDecoder')})"
        )
        lines.append(f"Left IDs:         {_fmt_ids(info.get('left_population'))}")
        lines.append(f"Right IDs:        {_fmt_ids(info.get('right_population'))}")
        lines.append(f"Smoothing:        {info.get('smoothing_tau_ms', 'n/a')} ms")
        lines.append(f"Center bias:      {info.get('center_bias', 'n/a')} Hz")
        lines.append(f"Scale:            {info.get('response_scale', 'n/a')} Hz")

    lines += ["", "Seeds", "-----"]
    lines.append(f"Game:             {seeds.get('game', 'n/a')}")
    lines.append(f"Brain A:          {seeds.get('brain_a', 'n/a')}")
    if seeds.get("brain_b") is not None:
        lines.append(f"Brain B:          {seeds.get('brain_b')}")

    lines += ["", "Mode", "----", "Offline simulation + replay"]
    block = "\n".join(lines)
    print_fn(block)
    return block
