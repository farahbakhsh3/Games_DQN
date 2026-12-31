"""Play backgammon yourself with the mouse.

Click one of your checkers (or the bar), then a highlighted destination (or the bear-off tray on
the right). Right-click or Esc cancels a selection. R starts a new game.
"""
from typing import List, Optional, Tuple

import pygame

from game import settings as S
from game.action import Action
from game.backgammon import legal_moves
from game.env import BackgammonEnv
from game.env_config import EnvConfig
from game.render import OFF, Hud, Renderer, hit_test


def destination(src: int, die: int) -> int:
    """Agent-frame target of a move: a point index, or OFF (-1) when bearing off."""
    dst = S.POINTS - die if src == S.BAR else src - die
    return OFF if dst < 0 else dst


class HumanGame:
    def __init__(self, scale: float = 1.0, seed: Optional[int] = None):
        self.scale = scale
        self.seed = seed
        self.wins = 0
        self.losses = 0

    def run(self) -> None:
        env = BackgammonEnv(EnvConfig(opponent="heuristic"), seed=self.seed)
        env.reset(self.seed)
        counted = False
        renderer = Renderer(self.scale, caption="Backgammon")
        hud = Hud(info="click a checker, then its destination   R = new game   Esc = quit")
        selected: Optional[int] = None
        try:
            while True:
                for event in renderer.events():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        return
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                        env.reset()
                        counted, selected = False, None
                    if env.done or event.type != pygame.MOUSEBUTTONDOWN:
                        continue
                    if event.button == 3:
                        selected = None
                        continue
                    if event.button != 1:
                        continue
                    x = event.pos[0] / renderer.size[0] * 1000
                    y = event.pos[1] / renderer.size[1] * 640
                    target = hit_test(x, y)
                    if target is None:
                        selected = None
                        continue
                    moves = legal_moves(env.pos, env.rem)
                    if selected is not None:
                        options = [(s, d) for s, d, _ in moves if s == selected and destination(s, d) == target]
                        if options:
                            env.step(Action.encode(*sorted(options)[0]))
                            selected = None
                            continue
                    selected = target if any(s == target for s, _d, _q in moves) else None
                if env.done and not counted:
                    counted = True
                    if env.won:
                        self.wins += 1
                    else:
                        self.losses += 1
                    hud.title = "YOU WIN" + (" - GAMMON" if env.gammon else "") if env.won else \
                        "YOU LOSE" + (" - GAMMON" if env.gammon else "")
                    hud.subtitle = "press R for a new game"
                hud.wins, hud.losses = self.wins, self.losses
                targets: List[int] = []
                if selected is not None:
                    targets = sorted({destination(s, d) for s, d, _q in legal_moves(env.pos, env.rem)
                                      if s == selected})
                renderer.draw(env.pos, env.rem, hud, selected, targets)
                renderer.tick(60)
        finally:
            renderer.close()
