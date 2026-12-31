"""pygame drawing code. Every picture is made from code (no image files): an original
night-garden board with a lime-green snake and glowing amber gems for food."""
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import pygame

from game import settings as S
from game.world import SnakeWorld

Color = Tuple[int, int, int]

BOARD_A, BOARD_B, BOARD_EDGE = (22, 40, 52), (26, 47, 60), (10, 20, 28)
HUD_BG, HUD_LINE = (14, 26, 36), (40, 70, 84)
HEAD, TAIL, DEAD = (140, 232, 96), (26, 120, 108), (150, 70, 70)
GEM, GEM_LIGHT, GEM_DARK = (255, 190, 60), (255, 236, 160), (196, 112, 28)
TEXT, TEXT_SHADOW, HINT = (240, 250, 245), (6, 12, 18), (170, 200, 200)


class WindowClosed(Exception):
    """Raised when the user closes the game window (or presses ESC) while watching an agent."""


@dataclass
class Hud:
    """Everything drawn on top of the world."""

    score: int = 0
    best: Optional[int] = None          # None = don't show it
    title: str = ""                     # big centred text (e.g. GAME OVER)
    subtitle: str = ""                  # small centred text
    info: str = ""                      # small text in the score bar


def _lerp(a: Color, b: Color, t: float) -> Color:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class Renderer:
    """Draws a SnakeWorld + HUD into a pygame window."""

    def __init__(self, cols: int = S.DEFAULT_GRID, rows: Optional[int] = None, scale: int = 1,
                 caption: str = "Pixel Snake"):
        pygame.init()
        self.cols, self.rows = cols, cols if rows is None else rows
        self.scale = max(1, int(scale))
        self.size = (self.cols * S.CELL, self.rows * S.CELL + S.HUD_HEIGHT)
        self.window = pygame.display.set_mode((self.size[0] * self.scale, self.size[1] * self.scale))
        pygame.display.set_caption(caption)
        self.canvas = pygame.Surface(self.size)
        self.clock = pygame.time.Clock()
        self.frame = 0
        self.font_big = pygame.font.SysFont("arial,verdana,dejavusans", 40, bold=True)
        self.font_mid = pygame.font.SysFont("arial,verdana,dejavusans", 24, bold=True)
        self.font = pygame.font.SysFont("arial,verdana,dejavusans", 15, bold=True)
        self.board = self._make_board()

    # ------------------------------------------------------------------ public
    def draw(self, world: SnakeWorld, hud: Hud) -> None:
        c = self.canvas
        c.fill(HUD_BG)
        c.blit(self.board, (0, S.HUD_HEIGHT))
        if world.food is not None:
            self._draw_gem(world.food)
        self._draw_snake(world)
        self._draw_hud(hud)
        if self.scale == 1:
            self.window.blit(c, (0, 0))
        else:
            pygame.transform.scale(c, self.window.get_size(), self.window)
        pygame.display.flip()

    def tick(self, fps: int) -> None:
        self.frame += 1
        self.clock.tick(fps)

    def quit_requested(self) -> bool:
        quit_now = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN
                                             and event.key == pygame.K_ESCAPE):
                quit_now = True
        return quit_now

    def close(self) -> None:
        pygame.quit()

    # ----------------------------------------------------------------- drawing
    def _make_board(self) -> pygame.Surface:
        surface = pygame.Surface((self.cols * S.CELL, self.rows * S.CELL))
        for y in range(self.rows):
            for x in range(self.cols):
                color = BOARD_A if (x + y) % 2 == 0 else BOARD_B
                surface.fill(color, (x * S.CELL, y * S.CELL, S.CELL, S.CELL))
        pygame.draw.rect(surface, BOARD_EDGE, surface.get_rect(), 3)
        return surface

    @staticmethod
    def _center(cell) -> Tuple[int, int]:
        return (cell[0] * S.CELL + S.CELL // 2, cell[1] * S.CELL + S.CELL // 2 + S.HUD_HEIGHT)

    def _draw_gem(self, cell) -> None:
        cx, cy = self._center(cell)
        pulse = 1.0 + 0.08 * math.sin(self.frame / 6.0)
        r = int(S.CELL * 0.36 * pulse)
        pygame.draw.circle(self.canvas, (60, 52, 36), (cx, cy), int(r * 1.5))      # soft glow
        points = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        pygame.draw.polygon(self.canvas, GEM, points)
        pygame.draw.polygon(self.canvas, GEM_DARK, [points[1], points[2], (cx, cy)])
        pygame.draw.polygon(self.canvas, GEM_LIGHT, [points[0], points[3], (cx, cy)])
        pygame.draw.polygon(self.canvas, GEM_DARK, points, 2)

    def _draw_snake(self, world: SnakeWorld) -> None:
        body = list(world.body)
        n = len(body)
        half = S.CELL // 2 - 3
        colors = [DEAD if not world.alive and not world.won else
                  _lerp(HEAD, TAIL, i / max(1, n - 1)) for i in range(n)]
        for i in range(n - 1, -1, -1):                       # tail first, head on top
            cx, cy = self._center(body[i])
            if i + 1 < n:                                    # connector towards the tail side
                tx, ty = self._center(body[i + 1])
                rect = pygame.Rect(min(cx, tx) - half, min(cy, ty) - half,
                                   abs(cx - tx) + 2 * half, abs(cy - ty) + 2 * half)
                pygame.draw.rect(self.canvas, colors[i], rect, border_radius=half)
            pygame.draw.circle(self.canvas, colors[i], (cx, cy), half)
        self._draw_head(world, colors[0])

    def _draw_head(self, world: SnakeWorld, color: Color) -> None:
        cx, cy = self._center(world.head)
        dx, dy = world.direction.vector
        pygame.draw.circle(self.canvas, color, (cx, cy), S.CELL // 2 - 2)
        for side in (-1, 1):                                  # two eyes, perpendicular offset
            ex = cx + dx * 5 + (-dy) * side * 6
            ey = cy + dy * 5 + dx * side * 6
            pygame.draw.circle(self.canvas, (250, 250, 250), (ex, ey), 4)
            if world.alive:
                pygame.draw.circle(self.canvas, (20, 24, 30), (ex + dx * 1, ey + dy * 1), 2)
            else:
                pygame.draw.line(self.canvas, (20, 24, 30), (ex - 2, ey - 2), (ex + 2, ey + 2), 2)
                pygame.draw.line(self.canvas, (20, 24, 30), (ex - 2, ey + 2), (ex + 2, ey - 2), 2)
        if world.alive:                                       # tiny tongue
            tx, ty = cx + dx * (S.CELL // 2), cy + dy * (S.CELL // 2)
            pygame.draw.line(self.canvas, (230, 70, 90), (cx + dx * 10, cy + dy * 10), (tx, ty), 2)

    # --------------------------------------------------------------------- HUD
    def _text(self, font: pygame.font.Font, text: str, center: Tuple[int, int],
              color: Color = TEXT) -> None:
        shadow = font.render(text, True, TEXT_SHADOW)
        label = font.render(text, True, color)
        rect = label.get_rect(center=center)
        self.canvas.blit(shadow, rect.move(2, 2))
        self.canvas.blit(label, rect)

    def _draw_hud(self, hud: Hud) -> None:
        w = self.size[0]
        pygame.draw.line(self.canvas, HUD_LINE, (0, S.HUD_HEIGHT - 1), (w, S.HUD_HEIGHT - 1), 2)
        label = self.font_mid.render(f"SCORE {hud.score}", True, TEXT)
        self.canvas.blit(label, (12, (S.HUD_HEIGHT - label.get_height()) // 2))
        right = f"BEST {hud.best}" if hud.best is not None else hud.info
        if right:
            text = self.font.render(right, True, HINT)
            self.canvas.blit(text, (w - text.get_width() - 12,
                                    (S.HUD_HEIGHT - text.get_height()) // 2))
        if hud.best is not None and hud.info:
            text = self.font.render(hud.info, True, HINT)
            self.canvas.blit(text, (w // 2 - text.get_width() // 2 + 20,
                                    (S.HUD_HEIGHT - text.get_height()) // 2))
        if hud.title:
            shade = pygame.Surface((w, 90), pygame.SRCALPHA)
            shade.fill((0, 0, 0, 120))
            mid_y = S.HUD_HEIGHT + self.rows * S.CELL // 2
            self.canvas.blit(shade, (0, mid_y - 45))
            self._text(self.font_big, hud.title, (w // 2, mid_y - 10))
            if hud.subtitle:
                self._text(self.font, hud.subtitle, (w // 2, mid_y + 26), HINT)
