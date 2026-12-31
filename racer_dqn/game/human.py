from pathlib import Path
from typing import Optional, Union

import pygame

from game import settings as S
from game.render import Hud, Renderer
from game.world import RaceWorld


class HighScoreStore:
    """Remembers the best score (cars overtaken) between runs in a tiny text file."""

    DEFAULT_PATH = Path(__file__).resolve().parent.parent / "racer_highscore.txt"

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
    """Playable version. UP / W = gas, DOWN / S = brake, LEFT / A and RIGHT / D = steer, ESC = quit.

    Overtake enough cars before the time of each day runs out. A crash only costs speed.
    """

    READY, RACING, OVER = "ready", "racing", "over"
    RESTART_DELAY = 45

    def __init__(self, scale: float = 2.0, seed: Optional[int] = None, stage: int = 1,
                 stages: int = S.DEFAULT_STAGES, store: Optional[HighScoreStore] = None):
        self.seed, self.stage = seed, stage
        self.world = RaceWorld(seed, stages=stages, start_stage=stage)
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

    def _handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                self.start_requested = True
        return True

    def _update(self) -> None:
        self.idle += 1
        start, self.start_requested = self.start_requested, False
        if self.state == self.READY and start:
            self.state = self.RACING
        elif self.state == self.OVER and start and self.idle > self.RESTART_DELAY:
            self.world.reset(self.seed, self.stage)
            self.state = self.RACING
        if self.state != self.RACING:
            return
        keys = pygame.key.get_pressed()
        steer = int(bool(keys[pygame.K_RIGHT] or keys[pygame.K_d])) - \
            int(bool(keys[pygame.K_LEFT] or keys[pygame.K_a]))
        pedal = int(bool(keys[pygame.K_UP] or keys[pygame.K_w])) - \
            int(bool(keys[pygame.K_DOWN] or keys[pygame.K_s]))
        if self.world.step(steer, pedal).done:
            self.state = self.OVER
            self.idle = 0
            if self.world.score > self.best:
                self.best = self.world.score
                self.store.save(self.best)

    def _draw(self) -> None:
        hud = Hud(score=self.world.score, best=self.best)
        if self.state == self.READY:
            hud.title = "PIXEL RACER"
            hud.subtitle = "UP gas  DOWN brake  LEFT/RIGHT steer - press any key"
        elif self.state == self.OVER:
            hud.title = "FINISHED!" if self.world.finished else "GAME OVER"
            hud.subtitle = "press any key to race again"
        self.renderer.draw(self.world, hud)
