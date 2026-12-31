from collections import deque
from pathlib import Path
from typing import Deque, Optional, Union

import pygame

from game import settings as S
from game.action import Direction
from game.render import Hud, Renderer
from game.world import SnakeWorld

KEYS = {pygame.K_UP: Direction.UP, pygame.K_w: Direction.UP,
        pygame.K_RIGHT: Direction.RIGHT, pygame.K_d: Direction.RIGHT,
        pygame.K_DOWN: Direction.DOWN, pygame.K_s: Direction.DOWN,
        pygame.K_LEFT: Direction.LEFT, pygame.K_a: Direction.LEFT}


class HighScoreStore:
    """Remembers the best score between runs in a tiny text file."""

    DEFAULT_PATH = Path(__file__).resolve().parent.parent / "snake_highscore.txt"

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
    """Playable version of the game.

    Arrow keys / WASD steer, ESC quits. SPACE (or any arrow key) starts / restarts.
    """

    READY, PLAYING, OVER = "ready", "playing", "over"
    RESTART_DELAY = 30          # frames after dying during which input is ignored

    def __init__(self, grid_size: int = S.DEFAULT_GRID, scale: int = 1,
                 seed: Optional[int] = None, speed: float = S.HUMAN_MOVES_PER_SECOND,
                 store: Optional[HighScoreStore] = None):
        self.seed = seed
        self.world = SnakeWorld(grid_size, seed=seed)
        self.store = store or HighScoreStore()
        self.renderer = Renderer(grid_size, grid_size, scale)
        self.best = self.store.load()
        self.state = self.READY
        self.frames_per_move = max(1, round(S.FPS / max(0.5, speed)))
        self.timer = 0
        self.idle = 0
        self.queue: Deque[Direction] = deque(maxlen=2)

    def run(self) -> None:
        try:
            while self._handle_events():
                self._update()
                self._draw()
                self.renderer.tick(S.FPS)
        finally:
            self.renderer.close()

    # ----------------------------------------------------------------- events
    def _handle_events(self) -> bool:
        """Returns False when the player wants to quit."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return False
            if event.key in KEYS:
                self._steer(KEYS[event.key])
            if event.key == pygame.K_SPACE and self.state != self.PLAYING:
                self._start()
        return True

    def _steer(self, wanted: Direction) -> None:
        if self.state != self.PLAYING:
            if self.state == self.OVER and self.idle <= self.RESTART_DELAY:
                return
            self._start()
        last = self.queue[-1] if self.queue else self.world.direction
        if wanted != last and (int(wanted) - int(last)) % 4 != 2:      # no U-turns
            self.queue.append(wanted)

    def _start(self) -> None:
        if self.state == self.OVER and self.idle <= self.RESTART_DELAY:
            return
        self.world.reset(self.seed)
        self.queue.clear()
        self.timer = 0
        self.state = self.PLAYING

    # ----------------------------------------------------------------- update
    def _update(self) -> None:
        self.idle += 1
        if self.state != self.PLAYING:
            return
        self.timer += 1
        if self.timer < self.frames_per_move:
            return
        self.timer = 0
        direction = self.queue.popleft() if self.queue else self.world.direction
        result = self.world.move(direction)
        if result.died or result.won:
            self.state = self.OVER
            self.idle = 0
            if self.world.score > self.best:
                self.best = self.world.score
                self.store.save(self.best)

    # ------------------------------------------------------------------- draw
    def _draw(self) -> None:
        hud = Hud(score=self.world.score, best=self.best)
        if self.state == self.READY:
            hud.title = "PIXEL SNAKE"
            hud.subtitle = "press an arrow key (or WASD) to start"
        elif self.state == self.OVER:
            hud.title = "BOARD FULL!" if self.world.won else "GAME OVER"
            hud.subtitle = "SPACE or an arrow key to play again"
        self.renderer.draw(self.world, hud)
