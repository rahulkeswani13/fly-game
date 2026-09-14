"""V1 loop: fly-vs-fly Pong, two brain states on ONE shared graph (Stage 12).

Shared (PLAN §34, §35, §38, §58): one immutable :class:`ConnectomeGraph`
instance, identical neural parameters, identical visual encoder, identical
decoder configuration, identical speed limits and rules. Separate: two
:class:`BrainState` dynamic states (seeds ``brain_a_seed`` / ``brain_b_seed``,
PLAN §39), two :class:`Retina` instances (independent low-pass filter state),
two :class:`SteeringDecoder` instances (independent §23 rate traces — same
JSON), and two egocentric observations.

Fly B faces the opposite direction (PLAN §16/§35): its raw error is negated
and its retina is called with ``mirrored=True`` — the pairing implemented once
in :func:`flypong.runtime.loop_common.raw_egocentric_error` /
:func:`...outer_tick`. Both flies run the byte-identical downstream pipeline.

Brain reset policy (PLAN §37): brains, decoders, and retinas are constructed
fresh at match start and NEVER reset afterwards. Between points the loop runs
a brief simulated pause (``pause_ticks`` blank-drive ticks with
``env.pause_tick()``) so neural state decays naturally through the transition.

Match end (PLAN §40): first to ``target_score`` (frozen config value, 5);
the env's frozen "alternate" serve policy flips the serve after every point.
Graph arrays are only ever read (PLAN §34, §56.3).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flypong.brain.decoder import SteeringDecoder
from flypong.brain.state import BrainState
from flypong.config import load_yaml
from flypong.connectome.graph import ConnectomeGraph
from flypong.pong.env import PongV1
from flypong.runtime import loop_common as lc
from flypong.runtime.recorder import RunRecorder
from flypong.vision.retina import Retina

__all__ = ["run_v1"]

_VISUAL_MAP_FILENAME = "visual_input_map.parquet"


def run_v1(
    *,
    duration_s: float | None = None,
    game_seed: int | None = None,
    brain_a_seed: int | None = None,
    brain_b_seed: int | None = None,
    target_score: int | None = None,
    record: bool = False,
    blackout: bool = False,
    pause_ticks: int = lc.DEFAULT_PAUSE_TICKS,
    name: str = "v1",
    runs_root: str | Path | None = None,
    processed_dir: str | Path | None = None,
    graph: Any = None,
    brain_a: Any = None,
    brain_b: Any = None,
    retina_a: Any = None,
    retina_b: Any = None,
    decoder_a: Any = None,
    decoder_b: Any = None,
    env: Any = None,
) -> lc.RunResult:
    """Run the V1 closed loop (PLAN §36) until ``target_score`` (or a cap).

    Parameters
    ----------
    duration_s:
        Optional simulated-time cap. ``None`` (default, PLAN §59) runs until
        the match ends at ``target_score``.
    game_seed, brain_a_seed, brain_b_seed:
        PLAN §39 seeds; ``None`` falls back to the frozen ``config/pong.yaml``
        values (``game_seed`` / ``brain_a_seed`` / ``brain_b_seed``).
    target_score:
        Match-end score override; ``None`` keeps the frozen config value.
    record, blackout, pause_ticks, name, runs_root, processed_dir:
        As in :func:`flypong.runtime.v0.run_v0` (blackout blanks BOTH flies'
        visual drive; sampled sets are ``visual_a/b`` and ``descending_a/b``).
    graph, brain_a, brain_b, retina_a, retina_b, decoder_a, decoder_b, env:
        Injected components (synthetic tests). Components left ``None`` are
        built fresh; both brains share ONE graph instance and both decoders
        load the same ``decoder_neurons.json`` (independent rate traces). The
        decoder load fails with the Stage 6 message until the JSON exists.
    """
    pong_cfg: dict[str, Any] = load_yaml("pong")
    if target_score is not None:
        pong_cfg = {**pong_cfg, "target_score": int(target_score)}

    if env is None:
        env = PongV1(pong_cfg, seed=game_seed)
    processed = Path(processed_dir) if processed_dir is not None else lc.default_processed_dir()
    graph = graph if graph is not None else ConnectomeGraph.load(processed)
    if retina_a is None:
        retina_a = Retina(processed / _VISUAL_MAP_FILENAME)
    if retina_b is None:
        retina_b = Retina(processed / _VISUAL_MAP_FILENAME)
    if decoder_a is None:
        # Fail fast on the missing Stage 6 artifact BEFORE allocating the
        # per-neuron brain states.
        decoder_a = SteeringDecoder.from_config(processed)
    if decoder_b is None:
        decoder_b = SteeringDecoder.from_config(processed)
    brain_cfg = load_yaml("brain")
    seed_a = (
        int(brain_a_seed)
        if brain_a_seed is not None
        else int(pong_cfg["brain_a_seed"])
    )
    seed_b = (
        int(brain_b_seed)
        if brain_b_seed is not None
        else int(pong_cfg["brain_b_seed"])
    )
    if brain_a is None:
        brain_a = BrainState(graph, brain_cfg, seed=seed_a)
    if brain_b is None:
        brain_b = BrainState(graph, brain_cfg, seed=seed_b)

    params = lc.TickParams.from_config(
        pong_cfg=pong_cfg, pause_ticks=pause_ticks, blackout=blackout
    )
    flies = (
        lc.FlyBinding(side="a", brain=brain_a, retina=retina_a, decoder=decoder_a),
        lc.FlyBinding(
            side="b", brain=brain_b, retina=retina_b, decoder=decoder_b, mirrored=True
        ),
    )

    lc.print_startup_block(
        version_label="V1",
        graph=graph,
        brains=(brain_a, brain_b),
        seeds={
            "game": env.seed,
            "brain_a": getattr(brain_a, "seed", seed_a),
            "brain_b": getattr(brain_b, "seed", seed_b),
        },
        decoder=decoder_a,
    )

    recorder: RunRecorder | None = None
    activity_sets: list[tuple[str, int, Any]] = []
    if record:
        recorder = RunRecorder(
            name=name,
            root=runs_root,
            version_label="V1",
            config=lc.build_run_config(
                pong_cfg=pong_cfg,
                runtime_extra={
                    "duration_s": duration_s,
                    "blackout": bool(blackout),
                    "pause_ticks": int(pause_ticks),
                },
                mirror_fly_b=True,
            ),
            seeds={
                "game_seed": env.seed,
                "brain_a_seed": seed_a,
                "brain_b_seed": seed_b,
            },
            decoder_info=lc.build_decoder_info(decoder_a),
        )
        activity_sets = lc.attach_sampled_sets(recorder, flies, graph=graph)
    hook = (
        lc.make_recorder_hook(recorder, n_flies=2, activity_sets=activity_sets)
        if recorder is not None
        else None
    )

    n_ticks = (
        max(1, int(round(float(duration_s) / params.dt_s)))
        if duration_s is not None
        else None
    )
    ticks_done = lc.run_outer_loop(env, flies, params, n_ticks=n_ticks, on_tick=hook)

    winner = None
    if env.done:
        winner = "a" if env.score_a > env.score_b else "b"
    summary = lc.summarize_env(
        env,
        n_ticks=ticks_done,
        duration_s=ticks_done * params.dt_s,
        version_label="V1",
        extra={
            "winner": winner,
            "blackout": bool(blackout),
            "pause_ticks": int(pause_ticks),
            "target_score": int(pong_cfg["target_score"]),
        },
    )
    if recorder is not None:
        recorder.finalize(summary=summary)
        return lc.RunResult(summary=summary, run_dir=recorder.run_dir, n_ticks=ticks_done, env=env)
    return lc.RunResult(summary=summary, run_dir=None, n_ticks=ticks_done, env=env)
