"""Play yourself or watch an agent (needs pygame).
  python racer_play.py                      # keyboard: arrows steer, SPACE = gas, DOWN = brake
  python racer_play.py --agent runs/base/best.pt
Esc / close the window to quit.  F = toggle 60 / 30 FPS."""
import argparse

import numpy as np
import pygame

from racer_game import RacerGame, W, H, ACTIONS, DAY_TICKS

SX, SY = 6, 3          # pixels are twice as wide as tall


class Screen:
    def __init__(self, fps=30):
        pygame.init()
        self.win = pygame.display.set_mode((W * SX, H * SY))
        pygame.display.set_caption("Highway racer")
        self.clock = pygame.time.Clock()
        self.fps = fps

    def show(self, frame, info=None):
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return False
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(frame.swapaxes(0, 1)))
        self.win.blit(pygame.transform.scale(surf, (W * SX, H * SY)), (0, 0))
        pygame.display.flip()
        self.clock.tick(self.fps * 4)       # agent acts every 4 ticks
        return True


def keys_to_action(k):
    gas = k[pygame.K_SPACE] or k[pygame.K_UP]
    brake = k[pygame.K_DOWN]
    r, l = k[pygame.K_RIGHT], k[pygame.K_LEFT]
    if brake:
        return 5 if r else (6 if l else 4)
    if gas:
        return 7 if r else (8 if l else 1)
    return 2 if r else (3 if l else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    scr = Screen()
    if a.agent:
        from dqn import Agent
        from racer_env import RacerEnv
        ag = Agent.load(a.agent)
        env = RacerEnv(max_steps=10 ** 9)
        obs = env.reset(a.seed)
        running = True
        while running:
            obs, r, done, info = env.step(ag.act(obs, 0.0))
            running = scr.show(env.render(), info)
            if done:
                obs = env.reset()
    else:
        g = RacerGame(a.seed)
        running = True
        while running:
            ev = g.step(keys_to_action(pygame.key.get_pressed()))
            running = scr.show(g.render())
            scr.clock.tick(30)
            if ev["game_over"]:
                g.reset()
