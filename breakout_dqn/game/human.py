"""Play Breakout yourself: Left / Right (or A / D), R = restart, Esc = quit."""
import os
from typing import Optional

import pygame

from game.breakout import Breakout
from game.render import Hud, Renderer

SCORE_FILE = "highscore_breakout.txt"


class HighScoreStore:
    def __init__(self, path: str = SCORE_FILE):
        self.path = path

    def load(self) -> int:
        try:
            with open(self.path) as f:
                return int(f.read().strip() or 0)
        except (OSError, ValueError):
            return 0

    def save(self, value: int) -> None:
        try:
            with open(self.path, "w") as f:
                f.write(str(int(value)))
        except OSError:
            pass


class HumanGame:
    def __init__(self, scale: float = 1.0, seed: Optional[int] = None):
        self.scale = scale
        self.seed = seed

    def run(self) -> None:
        store = HighScoreStore()
        best = store.load()
        game = Breakout(self.seed)
        renderer = Renderer(self.scale, caption="Pixel Breakout")
        hud = Hud(best=best, info="arrows / A D = move   R = restart   Esc = quit")
        try:
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                        return
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                        game = Breakout(self.seed)
                keys = pygame.key.get_pressed()
                direction = (1 if keys[pygame.K_RIGHT] or keys[pygame.K_d] else 0) - \
                            (1 if keys[pygame.K_LEFT] or keys[pygame.K_a] else 0)
                game.step(direction)
                if game.score > best:
                    best = game.score
                    store.save(best)
                hud.score, hud.best = game.score, best
                hud.title = "GAME OVER" if game.game_over else ""
                hud.subtitle = "press R to play again" if game.game_over else ""
                renderer.draw(game, hud)
                renderer.tick(60)
        finally:
            renderer.close()
