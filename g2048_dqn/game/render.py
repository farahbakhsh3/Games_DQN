"""pygame drawing code. Everything is drawn from code (no image files)."""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pygame

from game import settings as S
from game.board import Board

Color = Tuple[int, int, int]
BG, PANEL, EMPTY = (22, 24, 38), (34, 37, 58), (48, 52, 80)
TEXT, DIM, SHADOW = (245, 246, 250), (150, 158, 190), (8, 8, 16)
# one colour per tile exponent (1 = tile 2 ... 15); cool colours for small tiles, warm for big ones
PALETTE: List[Color] = [
    (0, 0, 0), (96, 118, 168), (88, 140, 190), (76, 168, 190), (70, 186, 150), (110, 196, 100),
    (176, 200, 80), (232, 196, 70), (240, 160, 60), (240, 120, 70), (232, 84, 90), (226, 70, 150),
    (190, 80, 210), (140, 90, 230), (96, 110, 240), (70, 140, 250),
]
WIDTH, HEIGHT = 480, 620
BOARD = 440
MARGIN = (WIDTH - BOARD) // 2
TOP = 150
GAP = 10
CELL = (BOARD - GAP * (S.SIZE + 1)) // S.SIZE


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
    """Draws a Board + HUD into a pygame window."""

    POP_FRAMES = 9

    def __init__(self, scale: float = 1.0, caption: str = "Pixel 2048"):
        pygame.init()
        self.scale = float(scale)
        self.window = pygame.display.set_mode((int(WIDTH * self.scale), int(HEIGHT * self.scale)))
        pygame.display.set_caption(caption)
        self.canvas = pygame.Surface((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.frame = 0
        self.prev = None
        self.pops: dict = {}                    # (row, col) -> (start_frame, kind)
        self.last_moves = -1
        fonts = "arial,dejavusans,helvetica"
        self.font_big = pygame.font.SysFont(fonts, 54, bold=True)
        self.font = pygame.font.SysFont(fonts, 22, bold=True)
        self.font_small = pygame.font.SysFont(fonts, 16, bold=True)

    # ------------------------------------------------------------------ public
    def draw(self, board: Board, hud: Hud) -> None:
        self._track_changes(board)
        c = self.canvas
        c.fill(BG)
        self._draw_header(board, hud)
        pygame.draw.rect(c, PANEL, (MARGIN, TOP, BOARD, BOARD), border_radius=14)
        for i in range(S.SIZE):
            for j in range(S.SIZE):
                x, y = self._cell_pos(i, j)
                pygame.draw.rect(c, EMPTY, (x, y, CELL, CELL), border_radius=10)
        for i in range(S.SIZE):
            for j in range(S.SIZE):
                if board.rows[i][j]:
                    self._draw_tile(i, j, board.rows[i][j])
        self._draw_footer(hud)
        if hud.title:
            shade = pygame.Surface((BOARD, 120), pygame.SRCALPHA)
            shade.fill((0, 0, 0, 170))
            c.blit(shade, (MARGIN, TOP + BOARD // 2 - 60))
            self._text(self.font_big, hud.title, (WIDTH // 2, TOP + BOARD // 2 - 16), center=True)
            if hud.subtitle:
                self._text(self.font_small, hud.subtitle, (WIDTH // 2, TOP + BOARD // 2 + 30), DIM,
                           center=True)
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
    def _track_changes(self, board: Board) -> None:
        if board.moves != self.last_moves:
            if self.prev is not None and board.moves == self.last_moves + 1:
                for i in range(S.SIZE):
                    for j in range(S.SIZE):
                        old, new = self.prev[i][j], board.rows[i][j]
                        if new and new != old:
                            self.pops[(i, j)] = (self.frame, "spawn" if old == 0 else "merge")
            else:
                self.pops.clear()
            self.prev, self.last_moves = board.rows, board.moves

    @staticmethod
    def _cell_pos(i: int, j: int) -> Tuple[int, int]:
        return MARGIN + GAP + j * (CELL + GAP), TOP + GAP + i * (CELL + GAP)

    def _draw_tile(self, i: int, j: int, exp: int) -> None:
        x, y = self._cell_pos(i, j)
        size = CELL
        pop = self.pops.get((i, j))
        if pop is not None:
            age = self.frame - pop[0]
            if age >= self.POP_FRAMES:
                del self.pops[(i, j)]
            else:
                t = age / self.POP_FRAMES
                factor = t if pop[1] == "spawn" else 1.0 + 0.18 * (1.0 - abs(2 * t - 1.0))
                size = max(4, int(CELL * factor))
                x, y = x + (CELL - size) // 2, y + (CELL - size) // 2
        color = PALETTE[min(exp, len(PALETTE) - 1)]
        pygame.draw.rect(self.canvas, color, (x, y, size, size), border_radius=10)
        light = tuple(min(255, v + 40) for v in color)
        pygame.draw.rect(self.canvas, light, (x, y, size, size // 6), border_top_left_radius=10,
                         border_top_right_radius=10)
        value = str(1 << exp)
        font = self.font_big if len(value) <= 2 else self.font if len(value) == 3 else \
            pygame.font.SysFont("arial,dejavusans,helvetica", 34 if len(value) == 4 else 26, bold=True)
        label = font.render(value, True, TEXT if exp > 2 else (240, 244, 255))
        if size == CELL:
            self.canvas.blit(label, label.get_rect(center=(x + size // 2, y + size // 2)))

    def _text(self, font, text: str, pos, color=TEXT, center: bool = False) -> None:
        label, shadow = font.render(text, True, color), font.render(text, True, SHADOW)
        rect = label.get_rect(center=pos) if center else label.get_rect(topleft=pos)
        self.canvas.blit(shadow, rect.move(1, 2))
        self.canvas.blit(label, rect)

    def _draw_header(self, board: Board, hud: Hud) -> None:
        self._text(self.font_big, "2048", (MARGIN, 18))
        self._box("SCORE", str(hud.score), WIDTH - MARGIN - 190, 20)
        best = hud.best if hud.best is not None else board.max_tile
        self._box("BEST" if hud.best is not None else "MAX TILE", str(best),
                  WIDTH - MARGIN - 90, 20)
        self._text(self.font_small, f"moves {board.moves}    biggest tile {board.max_tile}",
                   (MARGIN, 100), DIM)

    def _box(self, label: str, value: str, x: int, y: int) -> None:
        pygame.draw.rect(self.canvas, PANEL, (x, y, 86, 62), border_radius=8)
        self._text(self.font_small, label, (x + 43, y + 14), DIM, center=True)
        self._text(self.font, value, (x + 43, y + 40), center=True)

    def _draw_footer(self, hud: Hud) -> None:
        if hud.info:
            self._text(self.font, hud.info, (WIDTH // 2, TOP + BOARD + 36), DIM, center=True)
