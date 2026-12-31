"""pygame drawing code. Everything is drawn from code (no image files)."""
from dataclasses import dataclass
from typing import Optional, Tuple

import pygame

from game import settings as S
from game.pieces import KINDS, SHAPES, Shape
from game.tetris import Tetris

Color = Tuple[int, int, int]
BG, PANEL, GRID, EMPTY = (18, 20, 34), (30, 33, 54), (40, 44, 70), (24, 26, 44)
TEXT, DIM, SHADOW = (245, 246, 250), (150, 158, 190), (8, 8, 16)
COLORS = {"I": (70, 200, 230), "O": (240, 205, 70), "T": (170, 90, 220), "S": (90, 200, 110),
          "Z": (232, 84, 90), "J": (80, 110, 235), "L": (240, 150, 60)}
CELL = 28
BOARD_X, BOARD_Y = 20, 44
WIDTH = BOARD_X + CELL * S.COLS + 190
HEIGHT = BOARD_Y + CELL * S.ROWS + 20


class WindowClosed(Exception):
    """Raised when the user closes the game window (or presses ESC) while watching an agent."""


@dataclass
class Hud:
    """Everything drawn on top of the board."""

    score: int = 0
    best: Optional[int] = None
    title: str = ""
    subtitle: str = ""
    info: str = ""


class Renderer:
    """Draws a Tetris game + HUD into a pygame window."""

    def __init__(self, scale: float = 1.0, caption: str = "Pixel Tetris"):
        pygame.init()
        self.scale = float(scale)
        self.window = pygame.display.set_mode((int(WIDTH * self.scale), int(HEIGHT * self.scale)))
        pygame.display.set_caption(caption)
        self.canvas = pygame.Surface((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.frame = 0
        self.flash = {}                         # row -> frames left (line-clear flash)
        self.prev_lines = 0
        fonts = "arial,dejavusans,helvetica"
        self.font_big = pygame.font.SysFont(fonts, 34, bold=True)
        self.font = pygame.font.SysFont(fonts, 22, bold=True)
        self.font_small = pygame.font.SysFont(fonts, 16, bold=True)

    # ------------------------------------------------------------------ public
    def draw(self, game: Tetris, hud: Hud, falling: Optional[Tuple[Shape, int, int]] = None) -> None:
        c = self.canvas
        c.fill(BG)
        self._text(self.font_big, "TETRIS", (BOARD_X, 4))
        pygame.draw.rect(c, PANEL, (BOARD_X - 6, BOARD_Y - 6, CELL * S.COLS + 12, CELL * S.ROWS + 12),
                         border_radius=8)
        for r in range(S.ROWS):
            for col in range(S.COLS):
                v = int(game.grid[r, col])
                self._cell(r, col, COLORS[KINDS[v - 1]] if v else None)
        if falling is not None:
            shape, y, x = falling
            ghost = y
            while game.fits(shape, ghost + 1, x):
                ghost += 1
            for r, col in shape.cells:
                self._cell(ghost + r, x + col, None, outline=COLORS[shape.kind])
            for r, col in shape.cells:
                self._cell(y + r, x + col, COLORS[shape.kind])
        self._draw_panel(game, hud)
        if hud.title:
            shade = pygame.Surface((CELL * S.COLS, 110), pygame.SRCALPHA)
            shade.fill((0, 0, 0, 175))
            c.blit(shade, (BOARD_X, BOARD_Y + CELL * S.ROWS // 2 - 55))
            self._text(self.font_big, hud.title, (BOARD_X + CELL * S.COLS // 2, BOARD_Y + CELL * S.ROWS // 2 - 20),
                       center=True)
            if hud.subtitle:
                self._text(self.font_small, hud.subtitle,
                           (BOARD_X + CELL * S.COLS // 2, BOARD_Y + CELL * S.ROWS // 2 + 22), DIM, center=True)
        if self.scale == 1.0:
            self.window.blit(c, (0, 0))
        else:
            pygame.transform.smoothscale(c, self.window.get_size(), self.window)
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

    # ----------------------------------------------------------------- helpers
    def _cell(self, r: int, col: int, color: Optional[Color], outline: Optional[Color] = None) -> None:
        if r < 0 or r >= S.ROWS or col < 0 or col >= S.COLS:
            return
        x, y = BOARD_X + col * CELL, BOARD_Y + r * CELL
        rect = pygame.Rect(x + 1, y + 1, CELL - 2, CELL - 2)
        if color is None:
            if outline is not None:
                pygame.draw.rect(self.canvas, outline, rect, width=2, border_radius=4)
            else:
                pygame.draw.rect(self.canvas, EMPTY, rect, border_radius=3)
            return
        pygame.draw.rect(self.canvas, color, rect, border_radius=4)
        light = tuple(min(255, v + 50) for v in color)
        pygame.draw.rect(self.canvas, light, (rect.x, rect.y, rect.w, 5), border_top_left_radius=4,
                         border_top_right_radius=4)

    def _text(self, font, text: str, pos, color=TEXT, center: bool = False) -> None:
        label, shadow = font.render(text, True, color), font.render(text, True, SHADOW)
        rect = label.get_rect(center=pos) if center else label.get_rect(topleft=pos)
        self.canvas.blit(shadow, rect.move(1, 2))
        self.canvas.blit(label, rect)

    def _draw_panel(self, game: Tetris, hud: Hud) -> None:
        x0 = BOARD_X + CELL * S.COLS + 24
        self._text(self.font_small, "NEXT", (x0, BOARD_Y), DIM)
        pygame.draw.rect(self.canvas, PANEL, (x0, BOARD_Y + 22, 140, 90), border_radius=8)
        shape = SHAPES[game.next][0]
        size = 24
        ox = x0 + (140 - shape.width * size) // 2
        oy = BOARD_Y + 22 + (90 - shape.height * size) // 2
        for r, col in shape.cells:
            pygame.draw.rect(self.canvas, COLORS[game.next],
                             (ox + col * size + 1, oy + r * size + 1, size - 2, size - 2), border_radius=4)
        rows = [("SCORE", str(hud.score)), ("LINES", str(game.lines)), ("LEVEL", str(game.level)),
                ("PIECES", str(game.pieces))]
        if hud.best is not None:
            rows.append(("BEST", str(hud.best)))
        for i, (label, value) in enumerate(rows):
            y = BOARD_Y + 140 + i * 62
            self._text(self.font_small, label, (x0, y), DIM)
            self._text(self.font, value, (x0, y + 20))
        if hud.info:
            self._text(self.font_small, hud.info, (x0, BOARD_Y + CELL * S.ROWS - 24), DIM)
