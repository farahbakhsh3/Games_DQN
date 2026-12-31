import random
from typing import Optional

import pygame

from runner.constants import FPS, SCALE
from runner.highscore import HighScoreStore
from runner.hud import Hud
from runner.renderer import Renderer
from runner.scenery import Scenery
from runner.world import GameWorld


class HumanGame:
    """Playable version of the game (SPACE / UP = jump, DOWN = duck, ESC = quit)."""

    READY, PLAYING, OVER = "ready", "playing", "over"

    FLASH_FRAMES = 20           # score blinks for this long every 100 points
    NIGHT_EVERY = 700           # colours invert every 700 points

    def __init__(self, scale: int = SCALE, seed: Optional[int] = None,
                 store: Optional[HighScoreStore] = None):
        self.world = GameWorld(seed)
        self.scenery = Scenery(random.Random(seed))
        self.store = store or HighScoreStore()
        self.renderer = Renderer(scale)
        self.high_score = self.store.load()
        self.state = self.READY
        self.night = False
        self.flash = 0
        self._milestone = 0     # score // 100 of the previous frame

    # ------------------------------------------------------------------- loop
    def run(self) -> None:
        try:
            while self._handle_events():
                self._update()
                self._draw()
                self.renderer.tick(FPS)
        finally:
            self.renderer.close()

    def _handle_events(self) -> bool:
        """Returns False when the player wants to quit."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key in (pygame.K_SPACE, pygame.K_UP):
                    self._on_jump_key()
        return True

    def _on_jump_key(self) -> None:
        if self.state == self.OVER:
            self._restart()
        elif self.state == self.READY:
            self.state = self.PLAYING
            self.world.player.jump()
        else:
            self.world.player.jump()

    def _restart(self) -> None:
        self.world.reset()
        self.night = False
        self.flash = 0
        self._milestone = 0
        self.state = self.PLAYING

    # ----------------------------------------------------------------- update
    def _update(self) -> None:
        if self.flash:
            self.flash -= 1
        if self.state != self.PLAYING:
            return
        duck = bool(pygame.key.get_pressed()[pygame.K_DOWN])
        result = self.world.advance(duck)
        self.scenery.update(self.world.speed)
        self._check_milestones()
        if result.crashed:
            self.state = self.OVER
            if self.world.score_int > self.high_score:
                self.high_score = self.world.score_int
                self.store.save(self.high_score)

    def _check_milestones(self) -> None:
        milestone = self.world.score_int // 100
        if milestone > self._milestone:
            self.flash = self.FLASH_FRAMES
            if milestone // (self.NIGHT_EVERY // 100) > self._milestone // (self.NIGHT_EVERY // 100):
                self.night = not self.night
        self._milestone = milestone

    # ------------------------------------------------------------------- draw
    def _draw(self) -> None:
        hud = Hud(score=self.world.score_int, high_score=self.high_score,
                  show_score=not (self.flash and (self.flash // 4) % 2 == 0), night=self.night)
        if self.state == self.READY:
            hud.subtitle = "PRESS SPACE TO START"
        elif self.state == self.OVER:
            hud.title = "G A M E   O V E R"
            hud.subtitle = "SPACE to restart"
        self.renderer.draw(self.world, self.scenery, hud)
