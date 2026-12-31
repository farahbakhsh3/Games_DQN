from pathlib import Path
from typing import Optional, Union

import pygame

from game import settings as S
from game.pieces import rotation_count, shape_of
from game.render import Hud, Renderer
from game.tetris import Tetris


class HighScoreStore:
    """Remembers the best score between runs in a tiny text file."""

    DEFAULT_PATH = Path(__file__).resolve().parent.parent / "highscore_tetris.txt"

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
    """Playable version. LEFT / RIGHT move, UP or X rotate, Z rotate back, DOWN soft drop,
    SPACE hard drop, R restart, ESC quit. Same board and rules as the agent's version."""

    FPS = 60

    def __init__(self, scale: float = 1.0, seed: Optional[int] = None,
                 store: Optional[HighScoreStore] = None):
        self.seed = seed
        self.game = Tetris(seed)
        self.store = store or HighScoreStore()
        self.renderer = Renderer(scale)
        self.best = self.store.load()
        self.started = False
        self._new_piece()

    def _new_piece(self) -> None:
        self.rotation = 0
        self.y, self.x = self.game.spawn_position(self.game.current)
        self.timer = 0
        if not self.game.fits(shape_of(self.game.current, 0), self.y, self.x):
            self.game.game_over = True

    def run(self) -> None:
        try:
            while self._handle_events():
                if self.started and not self.game.game_over:
                    self._gravity()
                hud = Hud(score=self.game.score, best=self.best,
                          info="arrows move  Z/X rotate  SPACE drop")
                if not self.started:
                    hud.title, hud.subtitle = "TETRIS", "press any key"
                elif self.game.game_over:
                    hud.title, hud.subtitle = "GAME OVER", "press R to play again"
                falling = None
                if self.started and not self.game.game_over:
                    falling = (shape_of(self.game.current, self.rotation), self.y, self.x)
                self.renderer.draw(self.game, hud, falling)
                self.renderer.tick(self.FPS)
        finally:
            self.renderer.close()

    # ------------------------------------------------------------------ input
    def _handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return False
            if event.key == pygame.K_r:
                self.game.reset(self.seed)
                self._new_piece()
                self.started = True
                continue
            if not self.started:
                self.started = True
                continue
            if self.game.game_over:
                continue
            shape = shape_of(self.game.current, self.rotation)
            if event.key == pygame.K_LEFT and self.game.fits(shape, self.y, self.x - 1):
                self.x -= 1
            elif event.key == pygame.K_RIGHT and self.game.fits(shape, self.y, self.x + 1):
                self.x += 1
            elif event.key in (pygame.K_UP, pygame.K_x):
                self._rotate(1)
            elif event.key == pygame.K_z:
                self._rotate(-1)
            elif event.key == pygame.K_DOWN:
                self._step_down()
            elif event.key == pygame.K_SPACE:
                while self._step_down(lock=False):
                    pass
                self._lock()
        return True

    def _rotate(self, direction: int) -> None:
        count = rotation_count(self.game.current)
        new = (self.rotation + direction) % count
        shape = shape_of(self.game.current, new)
        for kick in (0, -1, 1, -2, 2):                      # a simple wall kick
            if self.game.fits(shape, self.y, self.x + kick):
                self.rotation, self.x = new, self.x + kick
                return

    # ---------------------------------------------------------------- gravity
    def _gravity(self) -> None:
        keys = pygame.key.get_pressed()
        delay = S.GRAVITY_FRAMES[min(self.game.level, len(S.GRAVITY_FRAMES) - 1)]
        if keys[pygame.K_DOWN]:
            delay = min(delay, 3)
        self.timer += 1
        if self.timer >= delay:
            self.timer = 0
            self._step_down()

    def _step_down(self, lock: bool = True) -> bool:
        shape = shape_of(self.game.current, self.rotation)
        if self.game.fits(shape, self.y + 1, self.x):
            self.y += 1
            return True
        if lock:
            self._lock()
        return False

    def _lock(self) -> None:
        shape = shape_of(self.game.current, self.rotation)
        self.game.lock_at(shape, self.y, self.x)
        if self.game.score > self.best:
            self.best = self.game.score
            self.store.save(self.best)
        if not self.game.game_over:
            self._new_piece()
