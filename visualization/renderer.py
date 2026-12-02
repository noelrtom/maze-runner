"""Pygame renderer for maze GIFs and optional interactive playback."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402
from PIL import Image  # noqa: E402

from config import START, TARGET, WALL

BACKGROUND = (241, 245, 249)
PANEL = (226, 232, 240)
FLOOR = (248, 250, 252)
GRID = (203, 213, 225)
WALL_COLOR = (30, 41, 59)
START_COLOR = (34, 197, 94)
TARGET_COLOR = (245, 158, 11)
AGENT_COLOR = (239, 68, 68)
TRAIL_AFTER = (37, 99, 235)
TRAIL_BEFORE = (239, 68, 68)
INK = (15, 23, 42)
MUTED = (71, 85, 105)
WHITE = (255, 255, 255)


def _init_pygame(headless: bool) -> None:
    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    else:
        os.environ.pop("SDL_VIDEODRIVER", None)
        os.environ.pop("SDL_AUDIODRIVER", None)
    pygame.display.init()
    pygame.font.init()


class MazeRenderer:
    """Draw the maze, a trail and a small HUD onto a pygame surface."""

    def __init__(
        self,
        layout: Sequence[str],
        cell_size: int = 38,
        margin: int = 24,
        hud_height: int = 86,
    ) -> None:
        self.layout = tuple(layout)
        self.rows = len(self.layout)
        self.cols = len(self.layout[0])
        self.cell_size = cell_size
        self.margin = margin
        self.hud_height = hud_height
        self.board_width = self.cols * cell_size
        self.board_height = self.rows * cell_size
        self.width = self.board_width + 2 * margin
        self.height = self.board_height + 2 * margin + hud_height
        self.size = (self.width, self.height)

        self.title_font = pygame.font.SysFont("dejavusans", 18, bold=True)
        self.body_font = pygame.font.SysFont("dejavusans", 14)
        self.cell_font = pygame.font.SysFont("dejavusans", max(12, cell_size // 2), bold=True)

        self.base = self._build_base()

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def _cell_center(self, row: int, col: int) -> tuple[int, int]:
        return (
            self.margin + col * self.cell_size + self.cell_size // 2,
            self.margin + row * self.cell_size + self.cell_size // 2,
        )

    def _cell_rect(self, row: int, col: int) -> pygame.Rect:
        return pygame.Rect(
            self.margin + col * self.cell_size,
            self.margin + row * self.cell_size,
            self.cell_size,
            self.cell_size,
        )

    # ------------------------------------------------------------------
    # Static board
    # ------------------------------------------------------------------
    def _build_base(self) -> pygame.Surface:
        surface = pygame.Surface(self.size)
        surface.fill(BACKGROUND)

        # HUD panel.
        pygame.draw.rect(
            surface,
            PANEL,
            pygame.Rect(0, self.height - self.hud_height, self.width, self.hud_height),
        )
        pygame.draw.line(
            surface,
            GRID,
            (0, self.height - self.hud_height),
            (self.width, self.height - self.hud_height),
            2,
        )

        for row, line in enumerate(self.layout):
            for col, cell in enumerate(line):
                rect = self._cell_rect(row, col)
                if cell == WALL:
                    pygame.draw.rect(surface, WALL_COLOR, rect)
                else:
                    pygame.draw.rect(surface, FLOOR, rect)
                    pygame.draw.rect(surface, GRID, rect, 1)

                if cell == START:
                    pygame.draw.rect(surface, START_COLOR, rect.inflate(-8, -8), border_radius=8)
                    label = self.cell_font.render("S", True, WHITE)
                    surface.blit(label, label.get_rect(center=rect.center))
                elif cell == TARGET:
                    pygame.draw.rect(surface, TARGET_COLOR, rect.inflate(-8, -8), border_radius=8)
                    label = self.cell_font.render("T", True, WHITE)
                    surface.blit(label, label.get_rect(center=rect.center))

        return surface

    # ------------------------------------------------------------------
    # Dynamic frame
    # ------------------------------------------------------------------
    def draw_frame(
        self,
        states: Sequence[tuple[int, int]],
        frame_index: int,
        title: str,
        total_reward: float | None = None,
        success: bool | None = None,
        before_training: bool = False,
    ) -> pygame.Surface:
        surface = self.base.copy()
        states = list(states)
        if not states:
            return surface

        frame_index = max(0, min(frame_index, len(states) - 1))
        trail_color = TRAIL_BEFORE if before_training else TRAIL_AFTER
        trail = pygame.Surface(self.size, pygame.SRCALPHA)
        points = [self._cell_center(row, col) for row, col in states[: frame_index + 1]]

        if len(points) >= 2:
            pygame.draw.lines(trail, (*trail_color, 110), False, points, max(3, self.cell_size // 9))
        for point in points[:-1]:
            pygame.draw.circle(trail, (*trail_color, 170), point, max(2, self.cell_size // 13))
        surface.blit(trail, (0, 0))

        row, col = states[frame_index]
        center = self._cell_center(row, col)
        pygame.draw.circle(surface, WHITE, center, self.cell_size // 2 - 3)
        pygame.draw.circle(surface, AGENT_COLOR, center, self.cell_size // 2 - 6)
        pygame.draw.circle(surface, WHITE, center, 3)

        # HUD text.
        x = self.margin
        y = self.height - self.hud_height + 14
        surface.blit(self.title_font.render(title, True, INK), (x, y))
        steps = max(0, frame_index)
        reward_text = "n/a" if total_reward is None else f"{total_reward:.1f}"
        success_text = "n/a" if success is None else ("YES" if success else "NO")
        info = f"Steps: {steps:3d}   Reward: {reward_text:>7}   Success: {success_text}"
        surface.blit(self.body_font.render(info, True, MUTED), (x, y + 30))

        return surface


def _to_pil(surface: pygame.Surface) -> Image.Image:
    data = pygame.image.tobytes(surface, "RGB")
    return Image.frombytes("RGB", surface.get_size(), data)


def record_gif(
    env: object,
    states: Sequence[tuple[int, int]],
    output_path: str | Path,
    *,
    title: str,
    total_reward: float | None = None,
    success: bool | None = None,
    fps: int = 4,
    max_frames: int = 160,
    hold_last: int = 4,
) -> Path:
    """Render a trajectory to an animated GIF (headless)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    states = list(states)
    if not states:
        raise ValueError("Cannot render an empty trajectory.")

    if max_frames and len(states) > max_frames:
        indices = np.linspace(0, len(states) - 1, max_frames).round().astype(int).tolist()
    else:
        indices = list(range(len(states)))

    _init_pygame(headless=True)
    try:
        renderer = MazeRenderer(env.layout)  # type: ignore[attr-defined]
        before_training = "BEFORE" in title.upper()
        frames = [
            _to_pil(
                renderer.draw_frame(
                    states,
                    index,
                    title,
                    total_reward=total_reward,
                    success=success,
                    before_training=before_training,
                )
            )
            for index in indices
        ]
        last = frames[-1]
        frames.extend([last] * max(1, hold_last))
        duration = max(20, int(1000 / max(1, fps)))
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=0,
            optimize=True,
        )
    finally:
        pygame.display.quit()
        pygame.font.quit()

    return output_path


def play_interactive(
    env: object,
    states: Sequence[tuple[int, int]],
    *,
    title: str,
    total_reward: float | None = None,
    success: bool | None = None,
    step_delay_ms: int = 260,
) -> None:
    """Open a pygame window and replay the trajectory."""
    states = list(states)
    if not states:
        return

    _init_pygame(headless=False)
    before_training = "BEFORE" in title.upper()
    try:
        renderer = MazeRenderer(env.layout)  # type: ignore[attr-defined]
        screen = pygame.display.set_mode(renderer.size)
        pygame.display.set_caption("Maze Runner - Q-Learning")
        clock = pygame.time.Clock()

        index = 0
        paused = False
        accumulator = 0
        running = True
        while running:
            delta = clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        index = 0
                        paused = False
                        accumulator = 0

            if not paused and index < len(states) - 1:
                accumulator += delta
                if accumulator >= step_delay_ms:
                    accumulator = 0
                    index += 1
                    if index == len(states) - 1:
                        paused = True

            frame = renderer.draw_frame(
                states,
                index,
                title,
                total_reward=total_reward,
                success=success,
                before_training=before_training,
            )
            screen.blit(frame, (0, 0))
            pygame.display.flip()
    finally:
        pygame.display.quit()
        pygame.font.quit()
