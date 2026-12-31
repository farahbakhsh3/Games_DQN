from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, List

from learning.network_spec import NetworkSpec
from game.action import Action
from game.env import OBS_SIZE
from game.env_config import EnvConfig
from game.reward import RewardConfig


@dataclass
class TrainConfig:
    """Every training hyper-parameter. The CLI defaults come from here."""

    # run
    out_dir: str = "runs/dqn"
    steps: int = 1_000_000
    seed: int = 0
    threads: int = 0                    # TF CPU threads (0 = TF default)
    num_envs: int = 8
    resume: str = ""
    time_limit_min: float = 0.0
    quiet: bool = False
    # environment / reward
    brick_reward: float = 1.0           # x brick points / 3
    wall_bonus: float = 3.0
    paddle_hit_reward: float = 0.1
    life_penalty: float = 2.0
    track_penalty: float = 0.02
    time_penalty: float = 0.005
    lives: int = 3
    frame_skip: int = 2                 # physics steps (1/60 s each) per decision
    max_episode_steps: int = 6000       # a decision = 2 physics steps (1/30 s)
    # model
    hidden: List[int] = field(default_factory=lambda: [128, 128])
    dueling: bool = True
    double: bool = True
    # optimisation
    lr: float = 3e-4
    lr_final: float = 3e-5              # < 0 keeps lr constant
    gamma: float = 0.99
    n_step: int = 4
    batch_size: int = 256
    utd: float = 0.25                   # gradient updates per environment step
    tau: float = 0.005                  # soft target update rate
    target_update_interval: int = 0     # > 0: hard copy every N updates instead
    grad_clip: float = 10.0
    huber_delta: float = 1.0
    # replay buffer
    buffer_size: int = 200_000
    learning_starts: int = 10_000
    per: bool = True
    per_alpha: float = 0.6
    per_beta: float = 0.4
    # exploration
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_decay_steps: int = 100_000
    # evaluation / saving
    eval_every: int = 10_000
    eval_episodes: int = 20
    eval_seed: int = 12345
    eval_max_steps: int = 3000
    target_score: float = 0.0
    save_every: int = 50_000
    keep_last: int = 0
    log_every: int = 5_000

    # ------------------------------------------------------------- derived
    def env_config(self) -> EnvConfig:
        return EnvConfig(RewardConfig(self.brick_reward, self.wall_bonus, self.paddle_hit_reward,
                                      self.life_penalty, self.track_penalty, self.time_penalty),
                         self.lives, self.frame_skip)

    def network_spec(self) -> NetworkSpec:
        return NetworkSpec(OBS_SIZE, Action.count(), list(self.hidden), self.dueling)

    def validate(self) -> None:
        """Raises ValueError listing every obviously wrong value."""
        problems = []
        if not self.hidden or any(h < 1 for h in self.hidden):
            problems.append("--hidden needs at least one positive layer size")
        for name in ("steps", "num_envs", "batch_size", "n_step", "buffer_size"):
            if getattr(self, name) < 1:
                problems.append(f"--{name.replace('_', '-')} must be >= 1")
        if self.utd <= 0:
            problems.append("--utd must be > 0")
        if not 0 < self.gamma <= 1:
            problems.append("--gamma must be in (0, 1]")
        if problems:
            raise ValueError("; ".join(problems))

    # ------------------------------------------------------- (de)serialising
    def to_dict(self) -> dict:
        return asdict(self)

    def with_changes(self, **changes: Any) -> "TrainConfig":
        return replace(self, **changes)

    @classmethod
    def from_dict(cls, data: dict) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_namespace(cls, namespace: Any) -> "TrainConfig":
        """Build from an argparse namespace (unknown / missing attributes are ignored)."""
        return cls.from_dict(vars(namespace))
