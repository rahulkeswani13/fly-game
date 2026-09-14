"""Offline replay of recorded runs (Stage 10; PLAN §41 Mode B, §45, §63).

Opens a PLAN §46 run directory produced by :class:`~flypong.runtime.recorder.RunRecorder`
and renders the match as a smooth local window, or dumps deterministic PNG
frames headlessly for verification (PLAN §56.12).

SEPARATION OF SIMULATION AND RENDERING (PLAN §45 — mandatory)
-------------------------------------------------------------
The replay renders **exactly the recorded ticks**: every coordinate, action,
rate, score and eye-view target comes from ``ticks.npz``; nothing is
recomputed (PLAN §13: the replay is a replay of the genuine simulation —
never a re-simulation). The renderer MAY interpolate between recorded ticks
for smooth display; this implementation deliberately does **not**: the
default playback mode is *nearest/step* — one recorded tick per displayed
frame — so the recorded coordinates remain the single source of truth and
replay output is bit-deterministic for a given run directory.

Playback (interactive)
----------------------
Runs at ``fps`` frames per second (default: the run's recorded ``game_hz``,
else 50 = one tick per frame); ``speed`` multiplies ticks advanced per frame.
Controls: ``space`` pause/resume, ``←``/``→`` step one tick, ``+``/``-``
change speed, ``ESC`` quit.

Headless frame dump
-------------------
:meth:`ReplayWindow.dump_frames` forces ``SDL_VIDEODRIVER=dummy``, renders
frames for ticks ``range(start, stop, step)`` and writes
``frame_<tick>.png`` files, then exits. This is how replay correctness is
tested without a display, and the PNG bytes are identical across repeated
dumps of the same run (deterministic fonts + recorded data only).

Eye views (PLAN §43): re-rendered via
:func:`~flypong.vision.observation.render_egocentric_view` from the recorded
``visual_target_a`` / ``visual_target_b`` — the exact values the simulation
passed to that function — with fly B's mirror flag taken from the run
config (PLAN §35, ``run.mirror_fly_b``, default ``True``). The fly's visual
stimulus is therefore reproduced, never re-derived from ball/paddle
geometry.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pygame

from flypong.logging_util import get_logger
from flypong.pong import renderer
from flypong.pong.renderer import compute_layout
from flypong.runtime.recorder import TICK_FIELDS, RecordedRun, RunRecorder
from flypong.vision.observation import render_egocentric_view

__all__ = ["ReplayWindow", "DEFAULT_FPS", "DEFAULT_WINDOW_SIZE"]

log = get_logger(__name__)

#: Fallback playback rate when the run does not record ``game_hz`` (PLAN §14).
DEFAULT_FPS = 50.0

#: PLAN §26 normalized-court fallbacks used when a run's pong config does
#: not record them (frozen repository defaults).
_DEFAULT_COURT = (-1.0, 1.0, -0.75, 0.75)
_DEFAULT_GEOMETRY = {
    "left_paddle_x": -0.92,
    "right_paddle_x": 0.92,
    "paddle_width": 0.03,
    "paddle_height": 0.28,
    "ball_radius": 0.025,
}


class ReplayWindow:
    """Replay one recorded run in a window or as headless PNG frames.

    Parameters
    ----------
    run:
        Run directory path (or an already-loaded :class:`RecordedRun`).
    fps:
        Display frames per second; ``None`` (default) uses the run's
        recorded ``game_hz`` else 50.
    speed:
        Ticks advanced per displayed frame (interactive playback).
    size:
        Window/frame size in pixels.
    start, stop, step:
        Default tick range for :meth:`dump_frames` (Python-slice semantics:
        ``stop`` exclusive; ``stop=None`` means "end of run"). Interactive
        playback plays from ``start`` to ``stop``.
    mirror_b:
        Override for fly B's mirror flag; ``None`` (default) reads the run
        config (``run.mirror_fly_b``, PLAN §35, default ``True``).
    raster_set:
        Name of the ``sampled_activity`` set to show in the raster band;
        ``None`` uses the first recorded set. Pass a name not in the run to
        disable the raster.
    raster_window:
        Number of activity rows shown in the raster band.
    eye_config:
        Optional mapping passed to :func:`render_egocentric_view` (defaults
        to the run's recorded ``vision`` config section, falling back to the
        repository ``config/vision.yaml``).
    """

    def __init__(
        self,
        run: str | Path | RecordedRun,
        *,
        fps: float | None = None,
        speed: float = 1.0,
        size: tuple[int, int] = renderer.DEFAULT_WINDOW_SIZE,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
        mirror_b: bool | None = None,
        raster_set: str | None = None,
        raster_window: int = 120,
        eye_config: Mapping[str, Any] | None = None,
    ) -> None:
        self.run: RecordedRun = run if isinstance(run, RecordedRun) else RunRecorder.load(run)

        missing = [f for f in TICK_FIELDS if f not in self.run.ticks]
        if missing:
            raise ValueError(
                f"run {self.run.run_dir} ticks.npz is missing §47 fields: {missing}"
            )

        self.fps = float(fps) if fps is not None else float(self.run.game_hz or DEFAULT_FPS)
        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {fps!r}")
        self.speed = float(speed)
        if self.speed <= 0:
            raise ValueError(f"speed must be positive, got {speed!r}")
        self.size = (int(size[0]), int(size[1]))
        self.start = max(0, int(start))
        self.stop = None if stop is None else int(stop)
        self.step = int(step)
        if self.step < 1:
            raise ValueError(f"step must be >= 1, got {step!r}")

        # Mirror flag (PLAN §35): explicit override beats the run config.
        self.mirror_b = bool(self.run.mirror_fly_b if mirror_b is None else mirror_b)

        # Recorded geometry (frozen pong config values; §26 fallbacks).
        pong = self.run.pong_config
        cx = pong.get("court_x", _DEFAULT_COURT[:2])
        cy = pong.get("court_y", _DEFAULT_COURT[2:])
        self._court = (
            float(cx[0]),
            float(cx[1]),
            float(cy[0]),
            float(cy[1]),
        )
        self._paddle_ax = float(pong.get("left_paddle_x", _DEFAULT_GEOMETRY["left_paddle_x"]))
        self._paddle_bx = float(pong.get("right_paddle_x", _DEFAULT_GEOMETRY["right_paddle_x"]))
        self._paddle_w = float(pong.get("paddle_width", _DEFAULT_GEOMETRY["paddle_width"]))
        self._paddle_h = float(pong.get("paddle_height", _DEFAULT_GEOMETRY["paddle_height"]))
        self._ball_r = float(pong.get("ball_radius", _DEFAULT_GEOMETRY["ball_radius"]))

        # Eye-view rendering config: the run's recorded vision section when
        # available (so replays are reproducible even if the repo config
        # later changes), otherwise the repository default.
        cfg_section = self.run.config.get("config", {})
        recorded_vision = (
            cfg_section.get("vision") if isinstance(cfg_section, Mapping) else None
        )
        self._eye_cfg: Mapping[str, Any] | None = (
            eye_config if eye_config is not None else recorded_vision
        )

        # Optional raster strip from sampled_activity.npz (PLAN §44).
        self.raster_set = raster_set
        self._raster_window_n = max(1, int(raster_window))
        self._raster_matrix: np.ndarray | None = None
        if raster_set is not None:
            if raster_set not in self.run.sampled_activity:
                raise KeyError(
                    f"raster set {raster_set!r} not in run; available: "
                    f"{sorted(self.run.sampled_activity)}"
                )
            self._raster_matrix = self.run.sampled_activity[raster_set]
        elif self.run.sampled_activity:
            first = next(iter(self.run.sampled_activity))
            self.raster_set = first
            self._raster_matrix = self.run.sampled_activity[first]

        self._layout = compute_layout(*self.size)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def n_ticks(self) -> int:
        """Number of recorded outer ticks."""
        return self.run.n_ticks

    @property
    def court(self) -> tuple[float, float, float, float]:
        """The world court ``(x_min, x_max, y_min, y_max)`` used for rendering."""
        return self._court

    @property
    def layout(self) -> dict[str, pygame.Rect]:
        """The spectator layout rects (copy; see
        :func:`flypong.pong.renderer.compute_layout`)."""
        return dict(self._layout)

    def _last_index(self) -> int:
        return max(0, self.run.n_ticks - 1)

    def tick_range(self, start: int | None = None, stop: int | None = None, step: int | None = None) -> range:
        """The tick index range rendered by :meth:`dump_frames`."""
        s = self.start if start is None else int(start)
        e = self.stop if stop is None else int(stop)
        p = self.step if step is None else int(step)
        last = self._last_index()
        if e is None:
            e = last + 1
        return range(s, min(e, last + 1), p)

    # ------------------------------------------------------------------
    # Frame rendering (recorded ticks only — never recomputed, PLAN §45)
    # ------------------------------------------------------------------

    def render_frame(self, tick: int) -> pygame.Surface:
        """Render the spectator view for one recorded tick (nearest/step).

        All displayed values are the recorded tick values; the eye views are
        the exact injected stimulus re-created through the same
        :func:`render_egocentric_view` call the simulation used. No
        interpolation is applied (see module docstring).
        """
        n = self.run.n_ticks
        if not 0 <= tick < n:
            raise IndexError(f"tick {tick} out of range [0, {n})")
        t = self.run.ticks
        layout = self._layout

        surf = pygame.Surface(self.size)
        surf.fill(renderer.BACKGROUND)

        renderer.draw_title(
            surf,
            layout["title"],
            int(t["score_a"][tick]),
            int(t["score_b"][tick]),
        )
        renderer.draw_court(surf, layout["court"], self._court)
        renderer.draw_paddle(
            surf,
            layout["court"],
            self._court,
            self._paddle_ax,
            float(t["paddle_a_y"][tick]),
            self._paddle_w,
            self._paddle_h,
            renderer.PADDLE_A_COLOR,
        )
        renderer.draw_paddle(
            surf,
            layout["court"],
            self._court,
            self._paddle_bx,
            float(t["paddle_b_y"][tick]),
            self._paddle_w,
            self._paddle_h,
            renderer.PADDLE_B_COLOR,
        )
        renderer.draw_ball(
            surf,
            layout["court"],
            self._court,
            float(t["ball_x"][tick]),
            float(t["ball_y"][tick]),
            self._ball_r,
            renderer.BALL_COLOR,
        )

        # Eye views: the exact visual stimulus the simulation injected
        # (recorded visual target through the same frozen renderer; PLAN §43).
        eye_a = render_egocentric_view(
            float(t["visual_target_a"][tick]), mirrored=False, config=self._eye_cfg
        )
        eye_b = render_egocentric_view(
            float(t["visual_target_b"][tick]), mirrored=self.mirror_b, config=self._eye_cfg
        )

        raster = self._raster_slice(tick)

        renderer.draw_bottom_strip(
            surf,
            layout,
            eye_image_a=eye_a,
            eye_image_b=eye_b,
            rates_a=(float(t["left_rate_a"][tick]), float(t["right_rate_a"][tick])),
            rates_b=(float(t["left_rate_b"][tick]), float(t["right_rate_b"][tick])),
            cmd_a=float(t["action_a"][tick]),
            cmd_b=float(t["action_b"][tick]),
            raster=raster,
        )
        renderer.draw_caption(surf, layout["caption"])
        return surf

    def _raster_slice(self, tick: int) -> np.ndarray | None:
        """(neurons x bins) window of sampled activity ending at ``tick``."""
        m = self._raster_matrix
        if m is None or m.shape[0] == 0:
            return None
        end = min(int(tick), m.shape[0] - 1)
        begin = max(0, end - self._raster_window_n + 1)
        if end < begin:
            return None
        return m[begin : end + 1].T

    # ------------------------------------------------------------------
    # Interactive playback
    # ------------------------------------------------------------------

    def play(self) -> None:
        """Open the replay window and play the recorded run (see controls).

        Raises ``pygame.error`` when no display is available — use
        :meth:`dump_frames` for headless rendering.
        """
        pygame.font.init()
        pygame.display.init()
        try:
            screen = pygame.display.set_mode(self.size)
            pygame.display.set_caption(f"Fly Pong replay — {self.run.run_dir.name}")
            clock = pygame.time.Clock()

            last = self._last_index()
            end = self.stop if self.stop is not None else last
            cursor = float(min(self.start, last))
            paused = False
            running = cursor <= min(end, last)

            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            running = False
                        elif event.key == pygame.K_SPACE:
                            paused = not paused
                        elif event.key == pygame.K_LEFT:
                            cursor = max(float(self.start), cursor - 1.0)
                        elif event.key == pygame.K_RIGHT:
                            cursor = min(float(min(end, last)), cursor + 1.0)
                        elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                            self.speed = min(10.0, self.speed * 1.25)
                            log.info("speed -> %.2fx", self.speed)
                        elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                            self.speed = max(0.1, self.speed / 1.25)
                            log.info("speed -> %.2fx", self.speed)

                idx = min(int(cursor), last)
                frame = self.render_frame(idx)
                if paused:
                    renderer.draw_text(
                        frame,
                        "paused (space resumes, arrows step)",
                        self._layout["title"],
                        size=18,
                        color=renderer.CAPTION_TEXT,
                        align="midbottom",
                    )
                screen.blit(frame, (0, 0))
                pygame.display.flip()
                clock.tick(self.fps)

                if not paused:
                    cursor += self.speed
                if cursor > min(end, last):
                    running = False
        finally:
            pygame.display.quit()

    # ------------------------------------------------------------------
    # Headless frame dump (PLAN §56.12 verification path)
    # ------------------------------------------------------------------

    def dump_frames(
        self,
        frames_out: str | Path,
        *,
        start: int | None = None,
        stop: int | None = None,
        step: int | None = None,
    ) -> list[Path]:
        """Render PNG frames for ``range(start, stop, step)`` and exit.

        Uses the SDL dummy video driver (headless), renders each selected
        recorded tick exactly once and writes ``frame_<tick>.png`` into
        ``frames_out``. Deterministic: two dumps of the same run produce
        identical PNG bytes. Returns the written paths in tick order.
        """
        out = Path(frames_out)
        out.mkdir(parents=True, exist_ok=True)

        # Force the dummy video driver *before* display init (headless-safe;
        # rendering itself never needs a real display, PLAN §45).
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.font.init()
        pygame.display.init()
        try:
            pygame.display.set_mode(self.size)  # dummy driver: no real window
            paths: list[Path] = []
            for idx in self.tick_range(start, stop, step):
                frame = self.render_frame(int(idx))
                path = out / f"frame_{int(idx):06d}.png"
                # pygame.image.save returns None on success in pygame 2.6 and
                # raises on failure; verify the artifact anyway.
                pygame.image.save(frame, str(path))
                if not path.is_file() or path.stat().st_size == 0:
                    raise RuntimeError(f"pygame.image.save produced no data for {path}")
                paths.append(path)
            log.info("dumped %d frames to %s", len(paths), out)
            return paths
        finally:
            pygame.display.quit()
