import math
from pathlib import Path
from typing import Optional, Union

import pygame

from game import settings as S
from game.render import Hud, Renderer
from game.world import LunarWorld


class HighScoreStore:
    """Remembers the best landing score between runs in a tiny text file."""

    DEFAULT_PATH = Path(__file__).resolve().parent.parent / "lunar_highscore.txt"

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

    UP / W / SPACE = main engine, LEFT / A and RIGHT / D = rotate, ESC = quit.
    Land softly on the striped pad (slow, upright, both feet on it). Any key starts / restarts.
    """

    READY, FLYING, OVER = "ready", "flying", "over"
    RESTART_DELAY = 40          # frames after landing / crashing during which input is ignored

    def __init__(self, scale: float = 1.0, seed: Optional[int] = None,
                 store: Optional[HighScoreStore] = None):
        self.seed = seed
        self.world = LunarWorld(seed)
        self.store = store or HighScoreStore()
        self.renderer = Renderer(scale)
        self.best = self.store.load()
        self.state = self.READY
        self.idle = 0
        self.start_requested = False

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
                self.start_requested = True
        return True

    # ----------------------------------------------------------------- update
    def _update(self) -> None:
        self.idle += 1
        start, self.start_requested = self.start_requested, False
        if self.state == self.READY and start:
            self.state = self.FLYING
        elif self.state == self.OVER and start and self.idle > self.RESTART_DELAY:
            self.world.reset(self.seed)
            self.state = self.FLYING
        if self.state != self.FLYING:
            return
        keys = pygame.key.get_pressed()
        main = keys[pygame.K_UP] or keys[pygame.K_w] or keys[pygame.K_SPACE]
        left = keys[pygame.K_LEFT] or keys[pygame.K_a]
        right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
        result = self.world.apply(main, left, right)
        if result.done:
            self.state = self.OVER
            self.idle = 0
            score = int(round(self.world.landing_score()))
            if score > self.best:
                self.best = score
                self.store.save(score)

    # ------------------------------------------------------------------- draw
    def _draw(self) -> None:
        hud = Hud(score=int(round(self.world.landing_score())), best=self.best)
        if self.state == self.READY:
            hud.title = "PIXEL LANDER"
            hud.subtitle = "UP = engine   LEFT / RIGHT = rotate   press any key to launch"
        elif self.state == self.OVER:
            hud.title = "LANDED!" if self.world.landed else "CRASHED"
            hud.subtitle = ("" if self.world.landed else f"({self.world.reason})   ") + \
                "press any key to fly again"
        self.renderer.draw(self.world, hud)
