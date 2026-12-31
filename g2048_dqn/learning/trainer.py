import json
import os
import random
import time
from collections import deque
from typing import List

import numpy as np

from learning.checkpoint import Checkpoint
from learning.checkpoint_meta import CheckpointMeta
from learning.config import TrainConfig
from learning.csv_log import CsvLog
from testing.eval_summary import EvalSummary
from testing.evaluator import Evaluator
from learning.nstep import NStepAccumulator
from learning.q_agent import QAgent
from learning.replay_buffer import ReplayBuffer
from learning.schedules import LinearSchedule
from learning.train_result import TrainResult
from game.env import Game2048Env


class Trainer:
    """The DQN training loop.

    Each iteration: step every parallel environment once (epsilon-greedy) -> store n-step
    transitions -> do ``utd`` gradient updates per env step -> log / evaluate / checkpoint.
    """

    TRAIN_HEADER = ["step", "episodes", "avg_score", "avg_steps", "avg_return", "eps", "loss",
                    "q_mean", "lr", "fps", "elapsed_s"]
    EVAL_HEADER = ["step", "mean", "std", "min", "max", "median", "p10", "steps", "crash_rate",
                   "mean_max_tile", "rate_1024", "rate_2048", "is_best"]
    MIN_BUFFER = 1000           # never learn from fewer transitions than this

    def __init__(self, cfg: TrainConfig, agent: QAgent):
        self.cfg = cfg
        self.agent = agent
        self.say = (lambda *args, **kwargs: None) if cfg.quiet else print
        self.env_config = cfg.env_config()
        self.agent.action_masking = self.env_config.action_mask
        self.rng = random.Random(cfg.seed)
        self.evaluator = Evaluator(self.env_config)
        os.makedirs(cfg.out_dir, exist_ok=True)

        n = cfg.num_envs
        self.envs = [Game2048Env(self.env_config, max_steps=cfg.max_episode_steps,
                               seed=cfg.seed * 1000 + i) for i in range(n)]
        self.observations = [env.reset() for env in self.envs]
        self.accumulators = [NStepAccumulator(cfg.n_step, cfg.gamma) for _ in range(n)]
        self.buffer = ReplayBuffer(cfg.buffer_size, agent.spec.obs_dim, prioritized=cfg.per,
                                   alpha=cfg.per_alpha, seed=cfg.seed)

        self.step = 0
        if cfg.resume:
            self._resume(cfg.resume)
        self.step0 = self.step
        remaining = max(1, cfg.steps - self.step0)
        self.epsilon = LinearSchedule(cfg.eps_start, cfg.eps_end, cfg.eps_decay_steps, self.step0)
        self.lr = LinearSchedule(cfg.lr, cfg.lr if cfg.lr_final < 0 else cfg.lr_final,
                                 remaining, self.step0)
        self.beta = LinearSchedule(cfg.per_beta, 1.0, remaining, self.step0)

        # bookkeeping
        self.episodes = 0
        self.episode_returns = [0.0] * n
        self.recent_scores = deque(maxlen=50)
        self.recent_lengths = deque(maxlen=50)
        self.recent_returns = deque(maxlen=50)
        self.losses: List[float] = []
        self.q_means: List[float] = []
        self.learn_steps = 0
        self.update_budget = 0.0
        self.best = -1.0
        self.best_step = 0
        self.stop = False
        self.saved_checkpoints: List[str] = []

    # ---------------------------------------------------------------- public
    def run(self) -> TrainResult:
        cfg = self.cfg
        with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
            json.dump(cfg.to_dict(), f, indent=2)
        self.train_log = CsvLog(os.path.join(cfg.out_dir, "train_log.csv"), self.TRAIN_HEADER)
        self.eval_log = CsvLog(os.path.join(cfg.out_dir, "eval_log.csv"), self.EVAL_HEADER)
        self.started = time.time()
        self.last_log_time, self.last_log_step = self.started, self.step
        self.next_log = self.step0 + cfg.log_every
        self.next_eval = self.step0 + cfg.eval_every
        self.next_save = self.step0 + cfg.save_every if cfg.save_every > 0 else None

        self.say(f"envs {cfg.num_envs} | buffer {self.buffer.capacity:,} | per {cfg.per} | "
                 f"n-step {cfg.n_step} | double {cfg.double} | dueling {cfg.dueling} | "
                 f"steps {cfg.steps:,}")
        try:
            while self.step < cfg.steps and not self.stop:
                self._collect()
                self._learn()
                self._maybe_log()
                if self.step >= self.next_eval:
                    self._evaluate()
                    self.next_eval += cfg.eval_every
                self._maybe_checkpoint()
                if cfg.time_limit_min > 0 and time.time() - self.started > cfg.time_limit_min * 60:
                    self.say("time limit reached")
                    break
        except KeyboardInterrupt:
            self.say("\ninterrupted - saving last.npz")

        if not self.stop:
            self._evaluate()            # final evaluation of the final weights
        self._save("last.npz")
        self.train_log.close()
        self.eval_log.close()

        best_path = os.path.join(cfg.out_dir, "best.npz")
        self.say(f"\ndone in {(time.time() - self.started) / 60:.1f} min | "
                 f"best eval {self.best:.1f} at step {self.best_step:,}")
        self.say(f"weights: {best_path}")
        self.say(f"next:    python main.py test --model {best_path} --render")
        return TrainResult(self.best, self.best_step, best_path)

    # ----------------------------------------------------------- collecting
    def _collect(self) -> None:
        actions = self.agent.act(self.observations, self.epsilon(self.step), self.rng)
        for i, env in enumerate(self.envs):
            action = int(actions[i])
            obs, reward, terminated, truncated, info = env.step(action)
            for transition in self.accumulators[i].add(self.observations[i], action, reward, obs,
                                                       terminated, truncated):
                self.buffer.add(transition)
            self.episode_returns[i] += reward
            if terminated or truncated:
                self.episodes += 1
                self.recent_scores.append(info["score"])
                self.recent_lengths.append(env.steps)
                self.recent_returns.append(self.episode_returns[i])
                self.episode_returns[i] = 0.0
                self.accumulators[i].reset()
                obs = env.reset()
            self.observations[i] = obs
        self.step += len(self.envs)

    # ------------------------------------------------------------- learning
    def _learn(self) -> None:
        cfg = self.cfg
        if self.step < self.step0 + cfg.learning_starts:
            return
        if len(self.buffer) < max(cfg.batch_size, self.MIN_BUFFER):
            return
        self.update_budget += len(self.envs) * cfg.utd
        updates = int(self.update_budget)
        self.update_budget -= updates
        if updates == 0:
            return
        self.agent.set_learning_rate(self.lr(self.step))
        beta = self.beta(self.step)
        for _ in range(updates):
            batch = self.buffer.sample(cfg.batch_size, beta)
            result = self.agent.learn(batch)
            self.buffer.update_priorities(batch.idx, result.td_abs)
            self.learn_steps += 1
            if self.learn_steps % 50 == 0:
                self.losses.append(result.loss)
                self.q_means.append(result.q_mean)

    # -------------------------------------------------------------- logging
    def _maybe_log(self) -> None:
        if self.step < self.next_log:
            return
        now = time.time()
        fps = (self.step - self.last_log_step) / max(1e-9, now - self.last_log_time)
        self.last_log_time, self.last_log_step = now, self.step
        eps = self.epsilon(self.step)

        def mean_or_blank(values, fmt):
            return fmt.format(np.mean(values)) if values else ""

        row = [self.step, self.episodes,
               mean_or_blank(self.recent_scores, "{:.1f}"),
               mean_or_blank(self.recent_lengths, "{:.0f}"),
               mean_or_blank(self.recent_returns, "{:.2f}"),
               f"{eps:.3f}", mean_or_blank(self.losses, "{:.4f}"),
               mean_or_blank(self.q_means, "{:.3f}"), f"{self.lr(self.step):.2e}",
               f"{fps:.0f}", f"{now - self.started:.0f}"]
        self.train_log.write(row)
        self.say(f"step {self.step:>9,} | ep {self.episodes:>6} | score {row[2] or '-':>7} | "
                 f"len {row[3] or '-':>6} | eps {eps:.2f} | loss {row[6] or '-':>7} | "
                 f"Q {row[7] or '-':>6} | {fps:,.0f} st/s")
        self.losses.clear()
        self.q_means.clear()
        self.next_log += self.cfg.log_every

    # ----------------------------------------------------------- evaluation
    def _evaluate(self) -> None:
        cfg = self.cfg
        results = self.evaluator.evaluate(self.agent, cfg.eval_episodes, cfg.eval_seed,
                                          cfg.eval_max_steps)
        s = EvalSummary.from_results(results)
        is_best = s.mean > self.best
        if is_best:
            self.best, self.best_step = s.mean, self.step
            self._save("best.npz", extra={"eval": s.to_dict()})
        self.eval_log.write([self.step, f"{s.mean:.1f}", f"{s.std:.1f}", s.minimum, s.maximum,
                             s.median, f"{s.p10:.1f}", f"{s.mean_steps:.0f}",
                             f"{s.crash_rate:.2f}", f"{s.mean_max_tile:.0f}", f"{s.rate_1024:.2f}",
                             f"{s.rate_2048:.2f}", int(is_best)])
        self.say(f"  [eval @ {self.step:>9,}] mean {s.mean:8.1f} ± {s.std:6.1f}  "
                 f"min {s.minimum:6.0f} max {s.maximum:6.0f}  max-tile {s.mean_max_tile:5.0f}  "
                 f"1024+ {s.rate_1024 * 100:3.0f}%  2048+ {s.rate_2048 * 100:3.0f}%  "
                 f"{'** new best **' if is_best else ''}")
        if cfg.target_score > 0 and s.mean >= cfg.target_score:
            self.say("  target score reached - stopping early")
            self.stop = True

    # ---------------------------------------------------------- checkpoints
    def _maybe_checkpoint(self) -> None:
        if self.next_save is None or self.step < self.next_save:
            return
        name = f"ckpt_{self.step:09d}.npz"
        self._save(name)
        self.saved_checkpoints.append(name)
        if self.cfg.keep_last > 0:
            while len(self.saved_checkpoints) > self.cfg.keep_last:
                old = self.saved_checkpoints.pop(0)
                try:
                    os.remove(os.path.join(self.cfg.out_dir, old))
                except OSError:
                    pass
        self._save("last.npz")
        self.next_save += self.cfg.save_every

    def _save(self, name: str, extra: dict = None) -> None:
        meta = CheckpointMeta(self.step, self.agent.spec, self.env_config, extra or {})
        Checkpoint.save(os.path.join(self.cfg.out_dir, name), self.agent.get_weights(), meta)

    def _resume(self, path: str) -> None:
        weights, meta = Checkpoint.load(path)
        if meta.spec != self.agent.spec:
            raise ValueError(f"{path} holds a different network ({meta.spec}) than the one "
                             f"being trained ({self.agent.spec}); check --hidden / --dueling")
        self.agent.set_weights(weights)
        self.step = meta.step
        self.say(f"resumed weights from {path} at step {self.step} "
                 f"(optimizer state starts fresh)")
