import math
from pathlib import Path
from typing import Optional, Union

import pygame

from game import settings as S
from game.render import Hud, Renderer
from game.world import FlappyWorld


class HighScoreStore:
    """Remembers the best score between runs in a tiny text file."""

    DEFAULT_PATH = Path(__file__).resolve().parent.parent / "flappy_highscore.txt"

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

    SPACE / UP / W / mouse click = flap, ESC = quit. After a crash, SPACE starts a new game.
    """

    READY, PLAYING, OVER = "ready", "playing", "over"
    RESTART_DELAY = 30          # frames after a crash during which input is ignored

    def __init__(self, scale: int = S.SCALE, seed: Optional[int] = None,
                 store: Optional[HighScoreStore] = None):
        self.seed = seed
        self.world = FlappyWorld(seed)
        self.store = store or HighScoreStore()
        self.renderer = Renderer(scale)
        self.best = self.store.load()
        self.state = self.READY
        self.idle = 0           # frame counter while waiting / after the crash
        self.flap_requested = False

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
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key in (pygame.K_SPACE, pygame.K_UP, pygame.K_w):
                    self.flap_requested = True
            elif event.type == pygame.MOUSEBUTTONDOWN:
                self.flap_requested = True
        return True

    # ----------------------------------------------------------------- update
    def _update(self) -> None:
        flap, self.flap_requested = self.flap_requested, False
        self.idle += 1
        if self.state == self.READY:
            self.world.y = S.START_Y + 6 * math.sin(self.idle / 9.0)     # hover while waiting
            self.world.frames = self.idle
            if flap:
                self.state = self.PLAYING
                self.world.reset(self.seed)
                flap = True
            else:
                return
        elif self.state == self.OVER:
            if flap and self.idle > self.RESTART_DELAY:
                self.world.reset(self.seed)
                self.state = self.PLAYING
                flap = False
            else:
                return
        result = self.world.advance(flap)
        if result.crashed:
            self.state = self.OVER
            self.idle = 0
            if self.world.score > self.best:
                self.best = self.world.score
                self.store.save(self.best)

    # ------------------------------------------------------------------- draw
    def _draw(self) -> None:
        hud = Hud(score=self.world.score, best=self.best)
        if self.state == self.READY:
            hud.title = "PIXEL FLAP"
            hud.subtitle = "press SPACE or click to flap"
        elif self.state == self.OVER:
            hud.title = "GAME OVER"
            hud.subtitle = "SPACE to play again"
        self.renderer.draw(self.world, hud)
