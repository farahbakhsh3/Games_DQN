"""Training of the hybrid agent: afterstate TD learning of a board-value function.

Many games run side by side. On every step each game picks the placement with the best
``reward + gamma * V(board after it)`` (with some random exploration); the value of the
*previous* board is then moved towards the best value available now (a game-over target when
no placement fits). The value network sees nine classic numbers about a board (holes,
bumpiness, heights, transitions, wells ...) - so it learns a heuristic by itself.
"""
import os
import random
import time
from collections import deque
from dataclasses import asdict, dataclass, field, fields
from typing import Any, List, Optional

import numpy as np

from game import settings as S
from game.afterstate import FEATURES, afterstates_of_grid, board_features
from game.env_config import EnvConfig
from game.tetris import Tetris
from learning.checkpoint import Checkpoint
from learning.checkpoint_meta import CheckpointMeta
from learning.csv_log import CsvLog
from learning.network_spec import NetworkSpec
from learning.search import SearchConfig, action_values
from learning.trainer import Trainer
from learning.value_net import ValueNet
from testing.episode_result import EpisodeResult
from testing.eval_summary import EvalSummary


@dataclass
class TDConfig:
    """Hyper-parameters of the hybrid trainer. CLI flags are generated from these fields."""

    out_dir: str = "runs/td"
    pieces: int = 1_000_000             # total pieces placed while learning (all games together)
    seed: int = 0
    num_envs: int = 32                  # games played in parallel
    hidden: List[int] = field(default_factory=lambda: [32])    # [] = a linear heuristic
    lr: float = 1e-3
    gamma: float = 0.99
    line_reward: float = 1.0            # x (0, 1, 3, 5, 8) for 0..4 lines at once
    survive_reward: float = 0.1         # per piece placed
    game_over_penalty: float = 2.0
    eps_start: float = 0.2              # probability of a random placement while learning
    eps_end: float = 0.01
    eps_decay_pieces: int = 300_000
    max_episode_pieces: int = 1500      # restart a game that survives this long
    depth: int = 2                      # search depth saved as the default (1 or 2)
    eval_every: int = 100_000           # pieces between evaluations (greedy, depth 1)
    eval_episodes: int = 10
    eval_seed: int = 12345
    eval_max_pieces: int = 1000
    save_every: int = 0                 # checkpoint period in pieces (0 = off)
    keep_last: int = 0
    log_every: int = 20_000
    time_limit_min: float = 0.0
    resume: str = ""
    quiet: bool = False

    def validate(self) -> None:
        problems = []
        for name in ("pieces", "num_envs", "eval_episodes", "max_episode_pieces"):
            if getattr(self, name) < 1:
                problems.append(f"--{name.replace('_', '-')} must be >= 1")
        if not self.hidden or any(h < 1 for h in self.hidden):
            if self.hidden:
                problems.append("--hidden sizes must be positive")
        if self.depth not in (1, 2):
            problems.append("--depth must be 1 or 2")
        if not 0 < self.gamma <= 1:
            problems.append("--gamma must be in (0, 1]")
        if self.lr <= 0:
            problems.append("--lr must be > 0")
        if problems:
            raise ValueError("; ".join(problems))

    def search_config(self) -> SearchConfig:
        return SearchConfig(self.gamma, self.line_reward, self.survive_reward, self.game_over_penalty)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_namespace(cls, namespace: Any) -> "TDConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in vars(namespace).items() if k in known})


def play_games(net: ValueNet, cfg: SearchConfig, episodes: int, seed: int, max_pieces: int,
               depth: int = 1) -> List[EpisodeResult]:
    """Plays full games greedily (episode i uses seed + i)."""
    results = []
    for i in range(episodes):
        g = Tetris(seed + i)
        while not g.game_over and g.pieces < max_pieces:
            actions, values = action_values(net, cfg, g.grid > 0, g.current, g.next, depth)
            if not actions:
                break
            g.place(actions[int(values.argmax())])
        results.append(EpisodeResult(seed + i, g.lines, g.pieces, 0.0, bool(g.game_over), g.score))
    return results


class TDTrainer:
    """Runs the TD learning loop, logs, evaluates and writes checkpoints."""

    def __init__(self, cfg: TDConfig):
        cfg.validate()
        self.cfg = cfg
        self.say = (lambda *a, **k: None) if cfg.quiet else print
        self.rng = random.Random(cfg.seed)
        self.search = cfg.search_config()
        self.net = ValueNet(FEATURES, cfg.hidden, seed=cfg.seed, lr=cfg.lr)
        self.pieces = 0
        if cfg.resume:
            weights, meta = Checkpoint.load(cfg.resume)
            if meta.extra.get("algo") != "td_tetris":
                raise ValueError("--resume needs a checkpoint made by `main.py td`")
            self.net = ValueNet(FEATURES, meta.extra.get("hidden", cfg.hidden), weights=weights, lr=cfg.lr)
            self.pieces = meta.step
        self.pieces0 = self.pieces
        os.makedirs(cfg.out_dir, exist_ok=True)
        self.train_log = CsvLog(os.path.join(cfg.out_dir, "train_log.csv"), Trainer.TRAIN_HEADER)
        self.eval_log = CsvLog(os.path.join(cfg.out_dir, "eval_log.csv"), Trainer.EVAL_HEADER)
        self.recent_lines = deque(maxlen=100)
        self.recent_pieces = deque(maxlen=100)
        self.games = 0
        self.best = -1.0
        self.best_step = 0
        self.saved: List[str] = []

    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, max(0.0, (self.pieces - self.pieces0) / max(1, c.eps_decay_pieces)))
        return c.eps_start + (c.eps_end - c.eps_start) * frac

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        cfg, net, sc = self.cfg, self.net, self.search
        n = cfg.num_envs
        games = [Tetris(cfg.seed * 1000 + i) for i in range(n)]
        prev: List[Optional[np.ndarray]] = [None] * n          # features of each game's last afterstate
        start = time.time()
        next_eval = self.pieces0 + cfg.eval_every
        next_log = self.pieces0 + cfg.log_every
        next_save = self.pieces0 + cfg.save_every if cfg.save_every else None
        err_sum, err_count = 0.0, 0
        self.say(f"TD learning: {cfg.pieces:,} pieces, {n} games in parallel, hidden {cfg.hidden}, "
                 f"search depth {cfg.depth} when playing")
        while self.pieces < cfg.pieces:
            xs, targets = [], []
            eps = self.epsilon()
            for i, g in enumerate(games):
                actions, grids, lines, landing = afterstates_of_grid(g.grid > 0, g.current)
                if not actions:                                  # game over: the last board was bad
                    if prev[i] is not None:
                        xs.append(prev[i])
                        targets.append(-sc.game_over_penalty)
                    self._finish(g)
                    games[i], prev[i] = Tetris(self.rng.randrange(1 << 30)), None
                    continue
                feats = board_features(grids, lines, landing)
                q = sc.reward(lines) + sc.gamma * net.value(feats)
                if prev[i] is not None:
                    xs.append(prev[i])
                    targets.append(float(q.max()))
                k = self.rng.randrange(len(actions)) if self.rng.random() < eps else int(q.argmax())
                g.place(actions[k])
                self.pieces += 1
                if g.pieces >= cfg.max_episode_pieces:           # a long survivor: start a new game
                    self._finish(g)
                    games[i], prev[i] = Tetris(self.rng.randrange(1 << 30)), None
                else:
                    prev[i] = self._features_after(grids, lines, landing, k, feats)
            if xs:
                err_sum += net.train(np.array(xs), np.array(targets, np.float32)) * len(xs)
                err_count += len(xs)
            if self.pieces >= next_log:
                self._log(start, err_sum / max(1, err_count))
                err_sum, err_count = 0.0, 0
                next_log += cfg.log_every
            if self.pieces >= next_eval:
                self._evaluate()
                next_eval += cfg.eval_every
            if next_save is not None and self.pieces >= next_save:
                self._save(f"ckpt_{self.pieces:010d}.npz")
                next_save += cfg.save_every
            if cfg.time_limit_min and (time.time() - start) / 60.0 >= cfg.time_limit_min:
                self.say("time limit reached")
                break
        self._evaluate()
        self._save("last.npz")
        self.train_log.close()
        self.eval_log.close()
        best_path = os.path.join(cfg.out_dir, "best.npz")
        self.say(f"done in {(time.time() - start) / 60:.1f} min | best eval {self.best:.0f} lines at "
                 f"{self.best_step:,} pieces\nweights: {best_path}\n"
                 f"next:    python main.py test --model {best_path} --render")
        return {"best": self.best, "best_step": self.best_step, "best_path": best_path,
                "pieces": self.pieces, "games": self.games}

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _features_after(grids, lines, landing, k, feats) -> np.ndarray:
        return feats[k]

    def _finish(self, g: Tetris) -> None:
        self.games += 1
        self.recent_lines.append(g.lines)
        self.recent_pieces.append(g.pieces)

    def _log(self, start: float, loss: float) -> None:
        elapsed = time.time() - start
        avg_lines = float(np.mean(self.recent_lines)) if self.recent_lines else ""
        avg_pieces = float(np.mean(self.recent_pieces)) if self.recent_pieces else ""
        fps = (self.pieces - self.pieces0) / max(elapsed, 1e-9)
        self.train_log.write([self.pieces, self.games,
                              f"{avg_lines:.1f}" if avg_lines != "" else "",
                              f"{avg_pieces:.0f}" if avg_pieces != "" else "", "", f"{self.epsilon():.3f}",
                              f"{loss:.4f}", "", f"{self.cfg.lr:.5f}", f"{fps:.0f}", f"{elapsed:.0f}"])
        shown = f"{avg_lines:.0f}" if avg_lines != "" else "-"
        self.say(f"pieces {self.pieces:>10,} | games {self.games:>7} | lines/game {shown:>6} | "
                 f"eps {self.epsilon():.2f} | {fps:,.0f} pieces/s | {elapsed / 60:5.1f} min")

    def _evaluate(self) -> None:
        cfg = self.cfg
        results = play_games(self.net, self.search, cfg.eval_episodes, cfg.eval_seed,
                             cfg.eval_max_pieces, 1)
        s = EvalSummary.from_results(results)
        is_best = s.mean > self.best
        if is_best:
            self.best, self.best_step = s.mean, self.pieces
            self._save("best.npz", extra={"eval": s.to_dict()})
        self.eval_log.write([self.pieces, f"{s.mean:.1f}", f"{s.std:.1f}", s.minimum, s.maximum,
                             s.median, f"{s.p10:.1f}", f"{s.mean_steps:.0f}", f"{s.crash_rate:.2f}",
                             f"{s.mean_points:.0f}", f"{s.rate_100:.2f}", f"{s.rate_500:.2f}",
                             int(is_best)])
        self.say(f"  [eval @ {self.pieces:>10,}] lines mean {s.mean:7.1f} ± {s.std:6.1f}  "
                 f"min {s.minimum:5.0f} max {s.maximum:5.0f}  pieces {s.mean_steps:5.0f}  "
                 f"game over {s.crash_rate * 100:3.0f}%  {'** new best **' if is_best else ''}")

    def _save(self, name: str, extra: Optional[dict] = None) -> None:
        path = os.path.join(self.cfg.out_dir, name)
        c = self.cfg
        info = {"algo": "td_tetris", "hidden": list(c.hidden), "depth": c.depth, "gamma": c.gamma,
                "line_reward": c.line_reward, "survive_reward": c.survive_reward,
                "game_over_penalty": c.game_over_penalty}
        info.update(extra or {})
        meta = CheckpointMeta(self.pieces, NetworkSpec(454, 40, [], False), EnvConfig(), info)
        Checkpoint.save(path, self.net.get_weights(), meta)
        if name.startswith("ckpt_"):
            self.saved.append(path)
            if c.keep_last > 0:
                while len(self.saved) > c.keep_last:
                    try:
                        os.remove(self.saved.pop(0))
                    except OSError:
                        pass
