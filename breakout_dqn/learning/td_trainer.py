"""Training of the hybrid agent: fitted value iteration with a simulator.

Every time the ball is about to be returned (a *decision point*) the simulator tries all 7
paddle offsets. Each gives (points earned, time used, the state it ends in). The value network
``V(state after a hit)`` is trained towards  max_offset [ reward + discount * V(next state) ]
(the Bellman backup), using a slowly-updated copy of the network for the bootstrap value. The
game itself is advanced with the epsilon-greedy choice. Only numpy is needed.
"""
import os
import random
import time
from collections import deque
from dataclasses import asdict, dataclass, field, fields
from typing import Any, List, Optional

import numpy as np

from game import settings as S
from game.breakout import Breakout
from game.env_config import EnvConfig
from learning.checkpoint import Checkpoint
from learning.checkpoint_meta import CheckpointMeta
from learning.csv_log import CsvLog
from learning.network_spec import NetworkSpec
from learning.planner import (CAP, HIT, MAX_ROLLOUT_STEPS, N_FEATURES, N_OFFSETS, OVER, WALL,
                              PlanConfig, candidate_backups, features, plan_values, rollout)
from learning.trainer import Trainer
from learning.value_net import ValueNet
from testing.episode_result import EpisodeResult
from testing.eval_summary import EvalSummary


@dataclass
class TDConfig:
    """Hyper-parameters of the hybrid trainer. CLI flags are generated from these fields."""

    out_dir: str = "runs/td"
    epochs: int = 150_000               # decision points (one per paddle hit / serve)
    seed: int = 0
    hidden: List[int] = field(default_factory=lambda: [64, 64])
    lr: float = 1e-3
    gamma_step: float = 0.999           # discount per physics step (1/60 s)
    point_scale: float = 0.1            # reward = points x this
    miss_penalty: float = 5.0           # value lost when the ball is missed
    lives: int = S.LIVES
    frame_skip: int = S.FRAME_SKIP
    eps_start: float = 0.3              # probability of a random offset while learning
    eps_end: float = 0.05
    eps_decay_epochs: int = 50_000
    buffer_size: int = 40_000
    batch_size: int = 256
    updates_per_epoch: int = 2
    warmup_epochs: int = 2_000
    target_every: int = 250             # epochs between copies of the bootstrap network
    max_episode_steps: int = 40_000     # physics steps; a longer game is restarted
    depth: int = 1                      # planning depth stored as the model default (1 or 2)
    eval_every: int = 20_000            # epochs between evaluations (greedy, depth 1)
    eval_episodes: int = 6
    eval_seed: int = 12345
    eval_max_steps: int = 3000          # decisions per evaluation game (= 100 s of game time)
    save_every: int = 0
    keep_last: int = 0
    log_every: int = 5_000
    time_limit_min: float = 0.0
    resume: str = ""
    quiet: bool = False

    def validate(self) -> None:
        problems = []
        for name in ("epochs", "eval_episodes", "batch_size", "buffer_size", "max_episode_steps",
                     "frame_skip", "lives"):
            if getattr(self, name) < 1:
                problems.append(f"--{name.replace('_', '-')} must be >= 1")
        if not self.hidden or any(h < 1 for h in self.hidden):
            problems.append("--hidden needs at least one positive layer size")
        if self.depth not in (1, 2):
            problems.append("--depth must be 1 or 2")
        if not 0 < self.gamma_step <= 1:
            problems.append("--gamma-step must be in (0, 1]")
        if self.lr <= 0:
            problems.append("--lr must be > 0")
        if problems:
            raise ValueError("; ".join(problems))

    def plan_config(self) -> PlanConfig:
        return PlanConfig(self.gamma_step, self.point_scale, self.miss_penalty, self.frame_skip)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_namespace(cls, namespace: Any) -> "TDConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in vars(namespace).items() if k in known})


def play_greedy(net: ValueNet, plan: PlanConfig, episodes: int, seed: int, max_steps: int,
                lives: int = S.LIVES, depth: int = 1) -> List[EpisodeResult]:
    """Plays full games, planning at every decision point; episode i uses seed + i.
    ``max_steps`` counts agent decisions (= physics steps / frame_skip)."""
    results = []
    limit = max_steps * plan.frame_skip
    for i in range(episodes):
        g = Breakout(seed + i, lives)
        while not g.game_over and g.steps < limit:
            if g.serving:
                values = plan_values(net, plan, g, 1)
            else:
                values = plan_values(net, plan, g, depth)
            r = rollout(g, _offset(values), plan.frame_skip, max_steps=limit - g.steps, copy=False)
            if r.end == OVER:
                break
        results.append(EpisodeResult(seed + i, g.score, g.steps // plan.frame_skip, 0.0,
                                     bool(g.game_over), g.bricks_broken, g.walls))
    return results


def _offset(values: np.ndarray) -> float:
    from learning.planner import OFFSETS
    return OFFSETS[int(np.argmax(values))]


class TDTrainer:
    """Runs the learning loop, logs, evaluates and writes checkpoints."""

    def __init__(self, cfg: TDConfig):
        cfg.validate()
        self.cfg = cfg
        self.say = (lambda *a, **k: None) if cfg.quiet else print
        self.rng = random.Random(cfg.seed)
        self.plan = cfg.plan_config()
        self.net = ValueNet(N_FEATURES, cfg.hidden, seed=cfg.seed, lr=cfg.lr)
        self.epochs = 0
        if cfg.resume:
            weights, meta = Checkpoint.load(cfg.resume)
            if meta.extra.get("algo") != "td_breakout":
                raise ValueError("--resume needs a checkpoint made by `main.py td`")
            self.net = ValueNet(N_FEATURES, meta.extra.get("hidden", cfg.hidden), weights=weights, lr=cfg.lr)
            self.epochs = meta.step
        self.epochs0 = self.epochs
        self.target = ValueNet(N_FEATURES, self.net.sizes[1:-1], weights=self.net.get_weights())
        n = cfg.buffer_size
        self.buf_x = np.zeros((n, N_FEATURES), np.float32)
        self.buf_r = np.zeros((n, N_OFFSETS), np.float32)
        self.buf_d = np.zeros((n, N_OFFSETS), np.float32)
        self.buf_t = np.zeros((n, N_OFFSETS), np.float32)
        self.buf_f = np.zeros((n, N_OFFSETS, N_FEATURES), np.float32)
        self.buf_n = 0
        self.buf_pos = 0
        os.makedirs(cfg.out_dir, exist_ok=True)
        self.train_log = CsvLog(os.path.join(cfg.out_dir, "train_log.csv"), Trainer.TRAIN_HEADER)
        self.eval_log = CsvLog(os.path.join(cfg.out_dir, "eval_log.csv"), Trainer.EVAL_HEADER)
        self.recent_score = deque(maxlen=50)
        self.recent_steps = deque(maxlen=50)
        self.games = 0
        self.best = -1.0
        self.best_step = 0
        self.saved: List[str] = []
        self.rng_np = np.random.default_rng(cfg.seed)
        self.q_mean = 0.0

    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, max(0.0, (self.epochs - self.epochs0) / max(1, c.eps_decay_epochs)))
        return c.eps_start + (c.eps_end - c.eps_start) * frac

    def _store(self, x, r, d, t, f) -> None:
        i = self.buf_pos
        self.buf_x[i], self.buf_r[i], self.buf_d[i], self.buf_t[i], self.buf_f[i] = x, r, d, t, f
        self.buf_pos = (i + 1) % self.cfg.buffer_size
        self.buf_n = min(self.buf_n + 1, self.cfg.buffer_size)

    def _update(self) -> float:
        idx = self.rng_np.integers(0, self.buf_n, self.cfg.batch_size)
        f = self.buf_f[idx]
        v = self.target.value(f.reshape(-1, N_FEATURES)).reshape(len(idx), N_OFFSETS)
        q = self.buf_r[idx] + self.buf_d[idx] * (1.0 - self.buf_t[idx]) * v
        y = q.max(axis=1)
        self.q_mean = float(y.mean())
        return self.net.train(self.buf_x[idx], y, clip=20.0)

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        cfg = self.cfg
        start = time.time()
        game = Breakout(cfg.seed * 1000 + 1, cfg.lives)
        next_eval = self.epochs0 + cfg.eval_every
        next_log = self.epochs0 + cfg.log_every
        next_save = self.epochs0 + cfg.save_every if cfg.save_every else None
        loss, loss_n = 0.0, 0
        self.say(f"fitted value iteration: {cfg.epochs:,} decision points, hidden {cfg.hidden}, "
                 f"planning depth {cfg.depth} when playing")
        while self.epochs < cfg.epochs:
            rewards, discounts, terminal, feats, nexts, ends = candidate_backups(game, self.plan)
            self._store(features(game), rewards, discounts, terminal, feats)
            if self.rng.random() < self.epsilon() or self.buf_n < cfg.warmup_epochs:
                k = self.rng.randrange(N_OFFSETS)
            else:
                k = int(np.argmax(rewards + discounts * (1.0 - terminal) * self.net.value(feats)))
            game = nexts[k]
            self.epochs += 1
            if ends[k] == OVER or game.steps >= cfg.max_episode_steps:
                self.games += 1
                self.recent_score.append(game.score)
                self.recent_steps.append(game.steps // cfg.frame_skip)
                game = Breakout(self.rng.randrange(1 << 30), cfg.lives)
            if self.buf_n >= cfg.warmup_epochs:
                for _ in range(cfg.updates_per_epoch):
                    loss += self._update()
                    loss_n += 1
                if self.epochs % cfg.target_every == 0:
                    self.target = ValueNet(N_FEATURES, self.net.sizes[1:-1], weights=self.net.get_weights())
            if self.epochs >= next_log:
                self._log(start, loss / max(1, loss_n))
                loss, loss_n = 0.0, 0
                next_log += cfg.log_every
            if self.epochs >= next_eval:
                self._evaluate()
                next_eval += cfg.eval_every
            if next_save is not None and self.epochs >= next_save:
                self._save(f"ckpt_{self.epochs:010d}.npz")
                next_save += cfg.save_every
            if cfg.time_limit_min and (time.time() - start) / 60.0 >= cfg.time_limit_min:
                self.say("time limit reached")
                break
        self._evaluate()
        self._save("last.npz")
        self.train_log.close()
        self.eval_log.close()
        best_path = os.path.join(cfg.out_dir, "best.npz")
        self.say(f"done in {(time.time() - start) / 60:.1f} min | best eval {self.best:.0f} points at "
                 f"{self.best_step:,} epochs\nweights: {best_path}\n"
                 f"next:    python main.py test --model {best_path} --render")
        return {"best": self.best, "best_step": self.best_step, "best_path": best_path,
                "epochs": self.epochs, "games": self.games}

    # ------------------------------------------------------------- helpers
    def _log(self, start: float, loss: float) -> None:
        elapsed = time.time() - start
        score = float(np.mean(self.recent_score)) if self.recent_score else None
        steps = float(np.mean(self.recent_steps)) if self.recent_steps else None
        speed = (self.epochs - self.epochs0) / max(elapsed, 1e-9)
        self.train_log.write([self.epochs, self.games, "" if score is None else f"{score:.1f}",
                              "" if steps is None else f"{steps:.0f}", "", f"{self.epsilon():.3f}",
                              f"{loss:.4f}", f"{self.q_mean:.3f}", f"{self.cfg.lr:.5f}",
                              f"{speed:.0f}", f"{elapsed:.0f}"])
        shown = "-" if score is None else f"{score:.0f}"
        self.say(f"epoch {self.epochs:>9,} | games {self.games:>6} | score {shown:>6} | "
                 f"eps {self.epsilon():.2f} | loss {loss:6.3f} | V {self.q_mean:6.2f} | "
                 f"{speed:,.0f} epochs/s | {elapsed / 60:5.1f} min")

    def _evaluate(self) -> None:
        cfg = self.cfg
        results = play_greedy(self.net, self.plan, cfg.eval_episodes, cfg.eval_seed,
                              cfg.eval_max_steps, cfg.lives, 1)
        s = EvalSummary.from_results(results)
        is_best = s.mean > self.best
        if is_best:
            self.best, self.best_step = s.mean, self.epochs
            self._save("best.npz", extra={"eval": s.to_dict()})
        self.eval_log.write([self.epochs, f"{s.mean:.1f}", f"{s.std:.1f}", s.minimum, s.maximum,
                             s.median, f"{s.p10:.1f}", f"{s.mean_steps:.0f}", f"{s.crash_rate:.2f}",
                             f"{s.mean_bricks:.0f}", f"{s.rate_wall:.2f}", f"{s.rate_2walls:.2f}",
                             int(is_best)])
        self.say(f"  [eval @ {self.epochs:>9,}] score {s.mean:7.1f} ± {s.std:6.1f}  min {s.minimum:5.0f} "
                 f"max {s.maximum:5.0f}  bricks {s.mean_bricks:5.1f}  wall cleared {s.rate_wall * 100:3.0f}%  "
                 f"out of lives {s.crash_rate * 100:3.0f}%  {'** new best **' if is_best else ''}")

    def _save(self, name: str, extra: Optional[dict] = None) -> None:
        path = os.path.join(self.cfg.out_dir, name)
        c = self.cfg
        info = {"algo": "td_breakout", "hidden": list(c.hidden), "depth": c.depth,
                "plan": self.plan.to_dict()}
        info.update(extra or {})
        env = EnvConfig(lives=c.lives, frame_skip=c.frame_skip)
        meta = CheckpointMeta(self.epochs, NetworkSpec(0, 3, [], False), env, info)
        Checkpoint.save(path, self.net.get_weights(), meta)
        if name.startswith("ckpt_"):
            self.saved.append(path)
            if c.keep_last > 0:
                while len(self.saved) > c.keep_last:
                    try:
                        os.remove(self.saved.pop(0))
                    except OSError:
                        pass
