"""V0 loop: one fly-controlled paddle vs. a reflecting wall (Stage 8; PLAN §29-33).

Per outer 20 ms tick (PLAN §14 order, implemented once in
:mod:`flypong.runtime.loop_common`): egocentric observation -> retinal drive
-> 20 ms neural advance -> signed decoder output -> paddle velocity -> compact
telemetry. The LEFT side is the fly; the right wall simply reflects the ball
(``PongV0``, PLAN §29); there is no AI opponent and V0 never scores, so a run
lasts ``duration_s`` of simulated time.

Black-screen sanity (PLAN §33): ``blackout=True`` replaces the visual drive
with a black image for the whole run (drive decays to zero) while every other
input stays identical — run the same configuration twice and compare paddle
behavior to check the loop is actually visually driven.

Recording (PLAN §46/§47): ``record=True`` writes a full run directory with
the compact §47 tick fields (plus ``paused``/``blank`` extra columns) and two
bounded sampled-activity sets per fly (PLAN §44, <= 64 neurons each):
``visual_a`` — 16 driven R1-R6 photoreceptors (fixed sampling seed) — and
``descending_a`` — the decoder's populations plus their graph neighbors, or a
seeded sample when no population indices exist.

All heavy components can be injected (tests with synthetic fixtures); any
component left as ``None`` is loaded from the repository's frozen config and
``data/processed`` artifacts. This module constructs components; it never
peeks at game state beyond the §16 error boundary in ``loop_common``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flypong.brain.decoder import SteeringDecoder
from flypong.brain.state import BrainState
from flypong.config import load_yaml
from flypong.connectome.graph import ConnectomeGraph
from flypong.pong.env import PongV0
from flypong.runtime import loop_common as lc
from flypong.runtime.recorder import RunRecorder
from flypong.vision.retina import Retina

__all__ = ["run_v0"]

#: Filename of the frozen visual input map inside the processed directory.
_VISUAL_MAP_FILENAME = "visual_input_map.parquet"


def run_v0(
    *,
    duration_s: float = 60.0,
    game_seed: int | None = None,
    brain_seed: int | None = None,
    target_score: int | None = None,
    record: bool = False,
    blackout: bool = False,
    pause_ticks: int = lc.DEFAULT_PAUSE_TICKS,
    name: str = "v0",
    runs_root: str | Path | None = None,
    processed_dir: str | Path | None = None,
    graph: Any = None,
    brain: Any = None,
    retina: Any = None,
    decoder: Any = None,
    env: Any = None,
) -> lc.RunResult:
    """Run the V0 closed loop (PLAN §30) and return a summary + optional dir.

    Parameters
    ----------
    duration_s:
        Simulated seconds to run (V0 never reaches ``done`` — endless
        practice mode, PLAN §29).
    game_seed, brain_seed:
        PLAN §39 seeds; ``None`` falls back to the frozen ``config/pong.yaml``
        values (``game_seed`` / ``brain_a_seed``).
    target_score:
        Accepted for CLI symmetry; V0 never awards points, so this only
        changes the recorded config value.
    record:
        Write a PLAN §46 run directory (``name`` under ``runs_root``).
    blackout:
        PLAN §33 black-screen sanity run: the retina is fed a black image all
        run (zero visual drive), everything else identical.
    pause_ticks:
        §37 simulated pause length after each miss (default 10 ticks).
    name, runs_root:
        Run-directory naming (only used when ``record=True``).
    processed_dir:
        Processed-data directory for the default graph/retina/decoder loads.
    graph, brain, retina, decoder, env:
        Injected components (synthetic tests). Any left ``None`` is built
        from the frozen config + processed artifacts; the decoder load fails
        with the Stage 6 message until ``decoder_neurons.json`` exists.
    """
    pong_cfg: dict[str, Any] = load_yaml("pong")
    if target_score is not None:
        pong_cfg = {**pong_cfg, "target_score": int(target_score)}

    if env is None:
        env = PongV0(pong_cfg, seed=game_seed)
    processed = Path(processed_dir) if processed_dir is not None else lc.default_processed_dir()
    graph = graph if graph is not None else ConnectomeGraph.load(processed)
    if retina is None:
        retina = Retina(processed / _VISUAL_MAP_FILENAME)
    if decoder is None:
        # Fail fast on the missing Stage 6 artifact BEFORE allocating the
        # per-neuron brain state.
        decoder = SteeringDecoder.from_config(processed)
    brain_cfg = load_yaml("brain")
    brain_seed_final = (
        int(brain_seed) if brain_seed is not None else int(pong_cfg["brain_a_seed"])
    )
    if brain is None:
        brain = BrainState(graph, brain_cfg, seed=brain_seed_final)

    params = lc.TickParams.from_config(
        pong_cfg=pong_cfg, pause_ticks=pause_ticks, blackout=blackout
    )
    flies = (lc.FlyBinding(side="a", brain=brain, retina=retina, decoder=decoder),)

    lc.print_startup_block(
        version_label="V0",
        graph=graph,
        brains=(brain,),
        seeds={"game": env.seed, "brain_a": getattr(brain, "seed", brain_seed_final)},
        decoder=decoder,
    )

    recorder: RunRecorder | None = None
    activity_sets: list[tuple[str, int, Any]] = []
    if record:
        recorder = RunRecorder(
            name=name,
            root=runs_root,
            version_label="V0",
            config=lc.build_run_config(
                pong_cfg=pong_cfg,
                runtime_extra={
                    "duration_s": float(duration_s),
                    "blackout": bool(blackout),
                    "pause_ticks": int(pause_ticks),
                },
                mirror_fly_b=True,
            ),
            seeds={"game_seed": env.seed, "brain_seed": brain_seed_final},
            decoder_info=lc.build_decoder_info(decoder),
        )
        activity_sets = lc.attach_sampled_sets(recorder, flies, graph=graph)
    hook = (
        lc.make_recorder_hook(recorder, n_flies=1, activity_sets=activity_sets)
        if recorder is not None
        else None
    )

    n_ticks = max(1, int(round(float(duration_s) / params.dt_s)))
    ticks_done = lc.run_outer_loop(env, flies, params, n_ticks=n_ticks, on_tick=hook)

    summary = lc.summarize_env(
        env,
        n_ticks=ticks_done,
        duration_s=ticks_done * params.dt_s,
        version_label="V0",
        extra={
            "blackout": bool(blackout),
            "pause_ticks": int(pause_ticks),
            "target_score": int(pong_cfg["target_score"]),
        },
    )
    if recorder is not None:
        recorder.finalize(summary=summary)
        return lc.RunResult(summary=summary, run_dir=recorder.run_dir, n_ticks=ticks_done, env=env)
    return lc.RunResult(summary=summary, run_dir=None, n_ticks=ticks_done, env=env)
