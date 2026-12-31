import random
import time
from typing import List

from game.action import Action
from game.env import RaceEnv
from game.env_config import EnvConfig
from game.render import Hud, Renderer, WindowClosed
from learning.q_agent import QAgent
from testing.episode_result import EpisodeResult


class AgentViewer:
    """Opens the game window and lets a trained agent fly (needs pygame)."""

    def __init__(self, agent: QAgent, env_config: EnvConfig, scale: float = 1.0, fps: int = 30,
                 pause_seconds: float = 1.2):
        self.agent = agent
        self.env_config = env_config
        self.scale = scale
        self.fps = fps if fps > 0 else 30          # frames per second (30 = real time)
        self.pause_seconds = pause_seconds

    def run(self, episodes: int, seed: int, max_steps: int, epsilon: float = 0.0,
            say=print) -> List[EpisodeResult]:
        renderer = Renderer(self.scale, caption="Pixel Racer - DQN agent")
        env = RaceEnv(self.env_config, max_steps=max_steps, seed=seed)
        rng = random.Random(seed)
        hud = Hud()
        results: List[EpisodeResult] = []

        def on_frame(e: RaceEnv) -> None:
            if renderer.quit_requested():
                raise WindowClosed()
            renderer.draw(e.world, hud)
            renderer.tick(self.fps)

        try:
            for episode in range(episodes):
                obs = env.reset(seed=seed + episode)
                total, done, info = 0.0, False, {"score": 0, "stage": 1, "finished": False,
                                                 "game_over": False}
                while not done:
                    action = int(self.agent.act([obs], epsilon, rng)[0])
                    hud.score = env.world.score
                    hud.info = Action(action).name.lower()
                    obs, reward, terminated, truncated, info = env.step(action, on_frame=on_frame)
                    total += reward
                    done = terminated or truncated
                results.append(EpisodeResult(seed + episode, int(info["score"]), env.steps, total,
                                             bool(info["game_over"]), bool(info["finished"]),
                                             int(info["stage"])))
                outcome = ("finished" if info["finished"] else
                           "game over" if info["game_over"] else "step limit")
                say(f"episode {episode + 1:>3}: cars {info['score']:>4}  stage {info['stage']}  "
                    f"steps {env.steps:>5}  crashes {info['crashes']}  {outcome}")
                hud.score = int(info["score"])
                hud.title = ("FINISHED!" if info["finished"] else
                             "GAME OVER" if info["game_over"] else "STEP LIMIT")
                for _ in range(max(1, int(self.pause_seconds * self.fps))):    # keep animating
                    if renderer.quit_requested():
                        raise WindowClosed()
                    renderer.draw(env.world, hud)
                    renderer.tick(self.fps)
                hud.title = ""
        except WindowClosed:
            say("window closed")
        finally:
            renderer.close()
        return results
