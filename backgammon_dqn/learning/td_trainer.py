"""Training of the hybrid agent by self-play temporal-difference learning (TD-Gammon style).

Both sides use the same value network. A position after a complete turn ("afterstate") is
valued by the win probability of the player who just moved. When the other player answers
with its own afterstate, the previous afterstate is moved towards  1 - V(that answer)  (its
win probability). The network is trained on a replay buffer of such (features, target) pairs.
"""
import os
import random
import time
from collections import deque
from dataclasses import asdict, dataclass, field, fields
from typing import Any, List, Optional

import numpy as np

from game import settings as S
from game.backgammon import Position, roll_to_dice, turn_outcomes
from game.env import BackgammonEnv
from game.env_config import EnvConfig
from game.reward import RewardConfig
from learning.checkpoint import Checkpoint
from learning.checkpoint_meta import CheckpointMeta
from learning.csv_log import CsvLog
from learning.features import N_FEATURES, position_features, values_of
from learning.hybrid_agent import HybridAgent
from learning.network_spec import NetworkSpec
from learning.trainer import Trainer
from learning.value_net import ValueNet
from testing.episode_result import EpisodeResult
from testing.eval_summary import EvalSummary

MAX_TURNS = 1000                 # a game this long is stopped (it practically never happens)


@dataclass
class TDConfig:
    """Hyper-parameters of the hybrid trainer. CLI flags are generated from these fields."""

    out_dir: str = "runs/td"
    games: int = 20_000                 # self-play games
    seed: int = 0
    hidden: List[int] = field(default_factory=lambda: [40])
    lr: float = 1e-3
    eps_start: float = 0.1              # probability of a random turn while learning
    eps_end: float = 0.0
    eps_decay_games: int = 10_000
    buffer_size: int = 100_000
    batch_size: int = 128
    updates_per_game: int = 8
    warmup_games: int = 20
    eval_every: int = 2_000             # games between evaluations
    eval_games: int = 200
    eval_seed: int = 12345
    eval_opponent: str = "heuristic"    # the opponent of the evaluation games: random | heuristic
    save_every: int = 0
    keep_last: int = 0
    log_every: int = 500
    time_limit_min: float = 0.0
    resume: str = ""
    quiet: bool = False

    def validate(self) -> None:
        problems = []
        for name in ("games", "eval_games", "batch_size", "buffer_size", "updates_per_game"):
            if getattr(self, name) < 1:
                problems.append(f"--{name.replace('_', '-')} must be >= 1")
        if not self.hidden or any(h < 1 for h in self.hidden):
            problems.append("--hidden needs at least one positive layer size")
        if self.lr <= 0:
            problems.append("--lr must be > 0")
        if self.eval_opponent not in ("random", "heuristic"):
            problems.append("--eval-opponent must be random or heuristic")
        if problems:
            raise ValueError("; ".join(problems))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_namespace(cls, namespace: Any) -> "TDConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in vars(namespace).items() if k in known})


def play_greedy(agent: HybridAgent, games: int, seed: int, opponent: str, max_decisions: int = 3000
                ) -> List[EpisodeResult]:
    """Plays full games with the agent (episode i uses seed + i) against a fixed opponent."""
    results = []
    env_config = EnvConfig(RewardConfig(), opponent)
    for i in range(games):
        env = BackgammonEnv(env_config, max_steps=max_decisions, seed=seed + i)
        obs = env.reset(seed=seed + i)
        total, done, info = 0.0, False, {"score": 0, "borne_off": 0, "gammon": 0, "won": False}
        terminated = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(agent.best_action(obs))
            total += reward
            done = terminated or truncated
        results.append(EpisodeResult(seed + i, int(info["score"]), env.steps, total,
                                     not info["won"] and terminated, int(info["borne_off"]), int(info["gammon"])))
    return results


class TDTrainer:
    """Self-play learning loop with logging, evaluation and checkpoints."""

    def __init__(self, cfg: TDConfig):
        cfg.validate()
        self.cfg = cfg
        self.say = (lambda *a, **k: None) if cfg.quiet else print
        self.rng = random.Random(cfg.seed)
        self.net = ValueNet(N_FEATURES, cfg.hidden, seed=cfg.seed, lr=cfg.lr)
        self.games = 0
        if cfg.resume:
            weights, meta = Checkpoint.load(cfg.resume)
            if meta.extra.get("algo") != "td_backgammon":
                raise ValueError("--resume needs a checkpoint made by `main.py td`")
            self.net = ValueNet(N_FEATURES, meta.extra.get("hidden", cfg.hidden), weights=weights, lr=cfg.lr)
            self.games = meta.step
        self.games0 = self.games
        n = cfg.buffer_size
        self.buf_x = np.zeros((n, N_FEATURES), np.float32)
        self.buf_y = np.zeros(n, np.float32)
        self.buf_n = 0
        self.buf_pos = 0
        os.makedirs(cfg.out_dir, exist_ok=True)
        self.train_log = CsvLog(os.path.join(cfg.out_dir, "train_log.csv"), Trainer.TRAIN_HEADER)
        self.eval_log = CsvLog(os.path.join(cfg.out_dir, "eval_log.csv"), Trainer.EVAL_HEADER)
        self.recent_len = deque(maxlen=100)
        self.recent_win = deque(maxlen=100)
        self.best = -1.0
        self.best_step = 0
        self.saved: List[str] = []
        self.np_rng = np.random.default_rng(cfg.seed)
        self.loss_sum, self.loss_n = 0.0, 0
        self.eval_games_done = -1

    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, max(0.0, (self.games - self.games0) / max(1, c.eps_decay_games)))
        return c.eps_start + (c.eps_end - c.eps_start) * frac

    def _push(self, x: np.ndarray, y: float) -> None:
        i = self.buf_pos
        self.buf_x[i], self.buf_y[i] = x, y
        self.buf_pos = (i + 1) % self.cfg.buffer_size
        self.buf_n = min(self.buf_n + 1, self.cfg.buffer_size)

    def _learn(self) -> None:
        idx = self.np_rng.integers(0, self.buf_n, self.cfg.batch_size)
        self.loss_sum += self.net.train(self.buf_x[idx], self.buf_y[idx], clip=10.0)
        self.loss_n += 1

    def _play_game(self) -> tuple:
        """One self-play game. Returns (length in turns, winner is the first mover?)."""
        p = Position.start()
        first = self.rng.random() < 0.5
        pending: Optional[np.ndarray] = None       # features of the previous afterstate of the other side
        turns = 0
        eps = self.epsilon()
        while turns < MAX_TURNS:
            dice = roll_to_dice(self.rng.randint(1, 6), self.rng.randint(1, 6))
            outs = turn_outcomes(p, dice)
            values = values_of(self.net, outs)
            if self.rng.random() < eps:
                k = self.rng.randrange(len(outs))
            else:
                k = int(np.argmax(values))
            chosen = outs[k]
            turns += 1
            x = position_features([chosen])[0]
            if chosen.won():
                self._push(x, 1.0)
                if pending is not None:
                    self._push(pending, 0.0)
                return turns, first
            if pending is not None:
                self._push(pending, 1.0 - float(values[k]))
            pending = x
            p = chosen.flip()
            first = not first
        return turns, first

    def run(self) -> dict:
        cfg = self.cfg
        start = time.time()
        next_eval = self.games0 + cfg.eval_every
        next_log = self.games0 + cfg.log_every
        next_save = self.games0 + cfg.save_every if cfg.save_every else None
        self.say(f"self-play TD learning: {cfg.games:,} games, hidden {cfg.hidden}")
        while self.games < cfg.games:
            length, _ = self._play_game()
            self.games += 1
            self.recent_len.append(length)
            if self.buf_n >= cfg.batch_size and self.games > self.games0 + cfg.warmup_games:
                for _ in range(cfg.updates_per_game):
                    self._learn()
            if self.games >= next_log:
                self._log(start)
                next_log += cfg.log_every
            if self.games >= next_eval:
                self._evaluate()
                next_eval += cfg.eval_every
            if next_save is not None and self.games >= next_save:
                self._save(f"ckpt_{self.games:08d}.npz")
                next_save += cfg.save_every
            if cfg.time_limit_min and (time.time() - start) / 60.0 >= cfg.time_limit_min:
                self.say("time limit reached")
                break
        if self.games != self.best_step_games():
            self._evaluate()
        self._save("last.npz")
        self.train_log.close()
        self.eval_log.close()
        best_path = os.path.join(cfg.out_dir, "best.npz")
        self.say(f"done in {(time.time() - start) / 60:.1f} min | best eval win rate {self.best:.3f} at "
                 f"{self.best_step:,} games\nweights: {best_path}\n"
                 f"next:    python main.py test --model {best_path} --render")
        return {"best": self.best, "best_step": self.best_step, "best_path": best_path,
                "games": self.games}

    def best_step_games(self) -> int:
        return self.games if self.eval_games_done == self.games else -1

    def _log(self, start: float) -> None:
        elapsed = time.time() - start
        length = float(np.mean(self.recent_len)) if self.recent_len else 0.0
        loss = self.loss_sum / max(1, self.loss_n)
        self.loss_sum, self.loss_n = 0.0, 0
        speed = (self.games - self.games0) / max(elapsed, 1e-9)
        self.train_log.write([self.games, self.buf_n, f"{length:.1f}", "", "", f"{self.epsilon():.3f}",
                              f"{loss:.4f}", "", f"{self.cfg.lr:.5f}", f"{speed:.1f}", f"{elapsed:.0f}"])
        self.say(f"game {self.games:>8,} | turns/game {length:5.1f} | eps {self.epsilon():.3f} | "
                 f"loss {loss:.4f} | {speed:6.1f} games/s | {elapsed / 60:5.1f} min")

    def _evaluate(self) -> None:
        cfg = self.cfg
        self.eval_games_done = self.games
        agent = HybridAgent(self.net)
        results = play_greedy(agent, cfg.eval_games, cfg.eval_seed, cfg.eval_opponent)
        s = EvalSummary.from_results(results)
        is_best = s.mean > self.best
        if is_best:
            self.best, self.best_step = s.mean, self.games
            self._save("best.npz", extra={"eval": s.to_dict()})
        self.eval_log.write([self.games, f"{s.mean:.3f}", f"{s.std:.3f}", s.minimum, s.maximum,
                             s.median, f"{s.p10:.3f}", f"{s.mean_steps:.0f}", f"{s.crash_rate:.3f}",
                             f"{s.mean_off:.1f}", f"{s.rate_gammon:.3f}", int(is_best)])
        self.say(f"  [eval @ {self.games:>8,}] win rate {s.mean:.3f} vs {cfg.eval_opponent} "
                 f"(gammons {s.rate_gammon * 100:4.1f}%, losses {s.crash_rate * 100:4.1f}%)"
                 f"{'  ** new best **' if is_best else ''}")

    def _save(self, name: str, extra: Optional[dict] = None) -> None:
        path = os.path.join(self.cfg.out_dir, name)
        c = self.cfg
        info = {"algo": "td_backgammon", "hidden": list(c.hidden)}
        info.update(extra or {})
        meta = CheckpointMeta(self.games, NetworkSpec(0, S.ACTIONS, [], False), EnvConfig(), info)
        Checkpoint.save(path, self.net.get_weights(), meta)
        if name.startswith("ckpt_"):
            self.saved.append(path)
            if c.keep_last > 0:
                while len(self.saved) > c.keep_last:
                    try:
                        os.remove(self.saved.pop(0))
                    except OSError:
                        pass
