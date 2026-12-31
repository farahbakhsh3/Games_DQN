from pathlib import Path
from typing import Optional, Union

import pygame

from game.action import Action
from game.board import Board
from game.render import Hud, Renderer

KEYS = {pygame.K_UP: Action.UP, pygame.K_w: Action.UP, pygame.K_RIGHT: Action.RIGHT,
        pygame.K_d: Action.RIGHT, pygame.K_DOWN: Action.DOWN, pygame.K_s: Action.DOWN,
        pygame.K_LEFT: Action.LEFT, pygame.K_a: Action.LEFT}


class HighScoreStore:
    """Remembers the best score between runs in a tiny text file."""

    DEFAULT_PATH = Path(__file__).resolve().parent.parent / "highscore_2048.txt"

    def __init__(self, path: Optional[Union[str, Path]] = None):
        self.path = Path(path) if path else self.DEFAULT_PATH

    def load(self) -> int:
        try:
            return int(self.path.read_text().strip())
        except (OSError, ValueError):
            return 0

    def save(self, value: int) -> None:
        try:
            self.path.write_text(str(int(value)))
        except OSError:
            pass


class HumanGame:
    """Playable version: arrows / WASD slide the tiles, R restarts, ESC quits."""

    FPS = 60

    def __init__(self, scale: float = 1.0, seed: Optional[int] = None,
                 store: Optional[HighScoreStore] = None):
        self.seed = seed
        self.board = Board(seed)
        self.store = store or HighScoreStore()
        self.renderer = Renderer(scale)
        self.best = self.store.load()
        self.over = False

    def run(self) -> None:
        try:
            while self._handle_events():
                hud = Hud(score=self.board.score, best=self.best,
                          info="arrows / WASD = move    R = restart")
                if self.over:
                    hud.title = "GAME OVER"
                    hud.subtitle = "press R to play again"
                self.renderer.draw(self.board, hud)
                self.renderer.tick(self.FPS)
        finally:
            self.renderer.close()

    def _handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return False
            if event.key == pygame.K_r:
                self.board.reset(self.seed)
                self.over = False
            elif event.key in KEYS and not self.over:
                result = self.board.move(KEYS[event.key])
                if result.game_over:
                    self.over = True
                if self.board.score > self.best:
                    self.best = self.board.score
                    self.store.save(self.best)
        return True
