"""Training of the hybrid agent: afterstate TD(0) learning of an n-tuple value function.

Many games run side by side (one numpy batch). On every step each game picks the move with the
best  reward + V(board after the slide)  (plus exploration noise), then the value of the
*previous* afterstate is moved towards  reward + V(new afterstate)  (0 when the game ended).
Only table entries that were used are changed, which is why this learns much faster than a
neural network on this game.
"""
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from typing import Any, List, Optional

import numpy as np

from game import settings as S
from game.env_config import EnvConfig
from game.vector import new_boards, slide, spawn
from learning.checkpoint import Checkpoint
from learning.checkpoint_meta import CheckpointMeta
from learning.csv_log import CsvLog
from learning.expectimax import NEG, action_values
from learning.network_spec import NetworkSpec
from learning.ntuple import NTupleNetwork
from learning.trainer import Trainer
from testing.eval_summary import EvalSummary
from testing.episode_result import EpisodeResult


@dataclass
class NTupleConfig:
    """Hyper-parameters of the hybrid trainer. CLI flags are generated from these fields."""

    out_dir: str = "runs/ntuple"
    moves: int = 100_000_000            # total moves played while learning (all games together)
    seed: int = 0
    num_envs: int = 128                 # games played in parallel
    alpha: float = 0.0025               # learning rate of every table entry
    epsilon: float = 0.0                # probability of a random move (0 works fine: the values start optimistic-neutral)
    depth: int = 2                      # search depth stored in the checkpoint (1 = greedy, 2 / 3 = expectimax)
    eval_every: int = 5_000_000         # moves between evaluations
    eval_episodes: int = 100
    eval_seed: int = 12345
    eval_max_moves: int = 20_000
    save_every: int = 20_000_000        # checkpoint period in moves (0 = off)
    keep_last: int = 0
    log_every: int = 1_000_000
    time_limit_min: float = 0.0
    resume: str = ""
    quiet: bool = False

    def validate(self) -> None:
        problems = []
        for name in ("moves", "num_envs", "eval_episodes"):
            if getattr(self, name) < 1:
                problems.append(f"--{name.replace('_', '-')} must be >= 1")
        if not 1 <= self.depth <= 3:
            problems.append("--depth must be 1, 2 or 3")
        if not 0 <= self.epsilon < 1:
            problems.append("--epsilon must be in [0, 1)")
        if self.alpha <= 0:
            problems.append("--alpha must be > 0")
        if problems:
            raise ValueError("; ".join(problems))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_namespace(cls, namespace: Any) -> "NTupleConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in vars(namespace).items() if k in known})


def greedy_games(net: NTupleNetwork, games: int, seed: int, max_moves: int, depth: int = 1
                 ) -> List[EpisodeResult]:
    """Plays ``games`` complete games at once (fast, vectorised). Game i uses a seed derived
    from ``seed`` and i, so different weights face the same tiles only statistically."""
    rng = np.random.default_rng(seed)
    boards = new_boards(games, rng)
    alive = np.ones(games, bool)
    score = np.zeros(games, np.int64)
    moves = np.zeros(games, np.int64)
    for _ in range(max_moves):
        idx = np.nonzero(alive)[0]
        if len(idx) == 0:
            break
        values = action_values(net, boards[idx], depth)
        best = values.argmax(axis=1)
        playable = values.max(axis=1) > NEG / 2
        alive[idx[~playable]] = False
        idx, best = idx[playable], best[playable]
        for a in range(4):
            pick = idx[best == a]
            if len(pick):
                new, gained, _, _ = slide(boards[pick], a)
                score[pick] += gained
                moves[pick] += 1
                spawn(new, rng)
                boards[pick] = new
    biggest = boards.max(axis=1).astype(int)
    return [EpisodeResult(seed + i, int(score[i]), int(moves[i]), float(score[i]),
                          not bool(alive[i]), 1 << int(biggest[i])) for i in range(games)]


class NTupleTrainer:
    """Runs the TD learning loop, logs, evaluates and writes checkpoints."""

    def __init__(self, cfg: NTupleConfig):
        cfg.validate()
        self.cfg = cfg
        self.say = (lambda *a, **k: None) if cfg.quiet else print
        self.rng = np.random.default_rng(cfg.seed)
        self.net = NTupleNetwork()
        self.moves = 0
        if cfg.resume:
            weights, meta = Checkpoint.load(cfg.resume)
            if meta.extra.get("algo") != "ntuple":
                raise ValueError("--resume needs a checkpoint made by `main.py ntuple`")
            self.net = NTupleNetwork(weights[0])
            self.moves = meta.step
        self.moves0 = self.moves
        os.makedirs(cfg.out_dir, exist_ok=True)
        self.train_log = CsvLog(os.path.join(cfg.out_dir, "train_log.csv"), Trainer.TRAIN_HEADER)
        self.eval_log = CsvLog(os.path.join(cfg.out_dir, "eval_log.csv"), Trainer.EVAL_HEADER)
        self.recent_scores = deque(maxlen=200)
        self.recent_moves = deque(maxlen=200)
        self.games = 0
        self.best = -1.0
        self.best_step = 0
        self.saved: List[str] = []

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        cfg, net = self.cfg, self.net
        n = cfg.num_envs
        boards = new_boards(n, self.rng)
        prev = np.zeros((n, 16), np.uint8)
        has_prev = np.zeros(n, bool)
        game_score = np.zeros(n, np.int64)
        game_moves = np.zeros(n, np.int64)
        start = time.time()
        next_eval = self.moves0 + cfg.eval_every
        next_log = self.moves0 + cfg.log_every
        next_save = self.moves0 + cfg.save_every if cfg.save_every else None
        err_sum, err_count, value_sum = 0.0, 0, 0.0
        rows = np.arange(n)
        self.say(f"n-tuple TD learning: {cfg.moves:,} moves, {n} games in parallel, "
                 f"alpha {cfg.alpha}, search depth {cfg.depth} when playing")
        while self.moves < cfg.moves:
            values = np.full((n, 4), NEG)
            afters, gains = [], []
            for a in range(4):
                after, gained, _, moved = slide(boards, a)
                afters.append(after)
                gains.append(gained)
                values[:, a] = np.where(moved, gained + net.value(after), NEG)
            best = values.argmax(axis=1)
            playable = values.max(axis=1) > NEG / 2
            if cfg.epsilon > 0:
                explore = self.rng.random(n) < cfg.epsilon
                if explore.any():
                    legal = values > NEG / 2
                    noise = np.where(legal, self.rng.random((n, 4)), -1.0)
                    best = np.where(explore, noise.argmax(axis=1), best)
            target = np.where(playable, values.max(axis=1), 0.0)       # TD target for the previous afterstate
            if has_prev.any():
                predicted = net.value(prev[has_prev])
                err = target[has_prev] - predicted
                net.update(prev[has_prev], cfg.alpha * err)
                err_sum += float(np.abs(err).sum())
                err_count += len(err)
                value_sum += float(predicted.sum())
            chosen = np.stack(afters)[best, rows]
            gained = np.stack(gains)[best, rows]
            game_score += np.where(playable, gained, 0)
            game_moves += playable
            prev = np.where(playable[:, None], chosen, prev)
            has_prev = playable.copy()
            boards = np.where(playable[:, None], chosen, boards)
            spawn(boards, self.rng)
            dead = ~playable
            if dead.any():
                for i in np.nonzero(dead)[0]:
                    self.recent_scores.append(int(game_score[i]))
                    self.recent_moves.append(int(game_moves[i]))
                self.games += int(dead.sum())
                boards[dead] = new_boards(int(dead.sum()), self.rng)
                has_prev[dead] = False
                game_score[dead] = 0
                game_moves[dead] = 0
            self.moves += int(playable.sum())

            if self.moves >= next_log:
                self._log(start, err_sum / max(1, err_count), value_sum / max(1, err_count))
                err_sum, err_count, value_sum = 0.0, 0, 0.0
                next_log += cfg.log_every
            if self.moves >= next_eval:
                self._evaluate()
                next_eval += cfg.eval_every
            if next_save is not None and self.moves >= next_save:
                self._save(f"ckpt_{self.moves:012d}.npz")
                next_save += cfg.save_every
            if cfg.time_limit_min and (time.time() - start) / 60.0 >= cfg.time_limit_min:
                self.say("time limit reached")
                break
        self._evaluate()
        self._save("last.npz")
        self.train_log.close()
        self.eval_log.close()
        best_path = os.path.join(cfg.out_dir, "best.npz")
        self.say(f"done in {(time.time() - start) / 60:.1f} min | best eval {self.best:.0f} at "
                 f"{self.best_step:,} moves\nweights: {best_path}\n"
                 f"next:    python main.py test --model {best_path} --render")
        return {"best": self.best, "best_step": self.best_step, "best_path": best_path,
                "moves": self.moves, "games": self.games}

    # ------------------------------------------------------------- helpers
    def _log(self, start: float, loss: float, q_mean: float) -> None:
        elapsed = time.time() - start
        avg_score = float(np.mean(self.recent_scores)) if self.recent_scores else ""
        avg_moves = float(np.mean(self.recent_moves)) if self.recent_moves else ""
        fps = (self.moves - self.moves0) / max(elapsed, 1e-9)
        self.train_log.write([self.moves, self.games,
                              f"{avg_score:.1f}" if avg_score != "" else "",
                              f"{avg_moves:.0f}" if avg_moves != "" else "", "", "",
                              f"{loss:.2f}", f"{q_mean:.1f}", f"{self.cfg.alpha:.5f}", f"{fps:.0f}",
                              f"{elapsed:.0f}"])
        shown = f"{avg_score:.0f}" if avg_score != "" else "-"
        self.say(f"moves {self.moves:>12,} | games {self.games:>8} | score {shown:>7} | "
                 f"{fps:,.0f} moves/s | {elapsed / 60:5.1f} min")

    def _evaluate(self) -> None:
        cfg = self.cfg
        results = greedy_games(self.net, cfg.eval_episodes, cfg.eval_seed, cfg.eval_max_moves, 1)
        s = EvalSummary.from_results(results)
        is_best = s.mean > self.best
        if is_best:
            self.best, self.best_step = s.mean, self.moves
            self._save("best.npz", extra={"eval": s.to_dict()})
        self.eval_log.write([self.moves, f"{s.mean:.1f}", f"{s.std:.1f}", s.minimum, s.maximum,
                             s.median, f"{s.p10:.1f}", f"{s.mean_steps:.0f}",
                             f"{s.crash_rate:.2f}", f"{s.mean_max_tile:.0f}", f"{s.rate_1024:.2f}",
                             f"{s.rate_2048:.2f}", int(is_best)])
        self.say(f"  [eval @ {self.moves:>12,}] mean {s.mean:8.0f} ± {s.std:7.0f}  min {s.minimum:6.0f} "
                 f"max {s.maximum:7.0f}  max-tile {s.mean_max_tile:5.0f}  1024+ {s.rate_1024 * 100:3.0f}%  "
                 f"2048+ {s.rate_2048 * 100:3.0f}%  {'** new best **' if is_best else ''}")

    def _save(self, name: str, extra: Optional[dict] = None) -> None:
        path = os.path.join(self.cfg.out_dir, name)
        info = {"algo": "ntuple", "depth": self.cfg.depth, "alpha": self.cfg.alpha}
        info.update(extra or {})
        meta = CheckpointMeta(self.moves, NetworkSpec(276, 4, [], False), EnvConfig(), info)
        Checkpoint.save(path, [self.net.tables], meta, compress=True)   # 77 MB -> ~25 MB
        if name.startswith("ckpt_"):
            self.saved.append(path)
            if self.cfg.keep_last > 0:
                while len(self.saved) > self.cfg.keep_last:
                    try:
                        os.remove(self.saved.pop(0))
                    except OSError:
                        pass
