from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, List

from learning.network_spec import NetworkSpec
from game.action import Action
from game.env import RaceEnv
from game.env_config import EnvConfig
from game.reward import RewardConfig


@dataclass
class TrainConfig:
    """Every training hyper-parameter. The CLI defaults come from here."""

    # run
    out_dir: str = "runs/dqn"
    steps: int = 1_500_000
    seed: int = 0
    threads: int = 0                    # TF CPU threads (0 = TF default)
    num_envs: int = 8
    resume: str = ""
    time_limit_min: float = 0.0
    quiet: bool = False
    # environment / reward
    frame_skip: int = 3
    stages: int = 8                     # stages ("days") to clear to finish the race
    stack: int = 1                      # observations the agent sees at once (1 = no memory)
    start_stage_max: int = 5            # training episodes start at a random stage in [1, this]
    overtake_reward: float = 1.0        # per car overtaken (net)
    crash_penalty: float = 1.0
    offroad_penalty: float = 0.05       # per decision on the grass
    speed_reward: float = 0.02          # x speed / max speed per decision
    stage_bonus: float = 3.0
    game_over_penalty: float = 5.0
    finish_bonus: float = 10.0
    max_episode_steps: int = 2500
    # model
    hidden: List[int] = field(default_factory=lambda: [256, 256])
    dueling: bool = True
    double: bool = True
    # optimisation
    lr: float = 3e-4
    lr_final: float = 3e-5              # < 0 keeps lr constant
    gamma: float = 0.995
    n_step: int = 5
    batch_size: int = 256
    utd: float = 0.25                   # gradient updates per environment step
    tau: float = 0.005                  # soft target update rate
    target_update_interval: int = 0     # > 0: hard copy every N updates instead
    grad_clip: float = 10.0
    huber_delta: float = 1.0
    # replay buffer
    buffer_size: int = 300_000
    learning_starts: int = 10_000
    per: bool = True
    per_alpha: float = 0.6
    per_beta: float = 0.4
    # exploration
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_decay_steps: int = 200_000
    # evaluation / saving
    eval_every: int = 10_000
    eval_episodes: int = 20
    eval_seed: int = 12345
    eval_max_steps: int = 5000
    target_score: float = 0.0
    save_every: int = 50_000
    keep_last: int = 0
    log_every: int = 5_000

    # ------------------------------------------------------------- derived
    def env_config(self) -> EnvConfig:
        return EnvConfig(self.frame_skip, self.stages, 1, self.start_stage_max, RewardConfig(
            self.overtake_reward, self.crash_penalty, self.offroad_penalty, self.speed_reward,
            self.stage_bonus, self.game_over_penalty, self.finish_bonus), self.stack)

    def network_spec(self) -> NetworkSpec:
        return NetworkSpec(RaceEnv.OBS_SIZE * self.stack, Action.count(), list(self.hidden), self.dueling)

    def validate(self) -> None:
        """Raises ValueError listing every obviously wrong value."""
        problems = []
        if not self.hidden or any(h < 1 for h in self.hidden):
            problems.append("--hidden needs at least one positive layer size")
        for name in ("steps", "num_envs", "batch_size", "n_step", "frame_skip", "buffer_size", "stages"):
            if getattr(self, name) < 1:
                problems.append(f"--{name.replace('_', '-')} must be >= 1")
        if self.stack < 1:
            problems.append("--stack must be >= 1")
        if not 1 <= self.start_stage_max <= self.stages:
            problems.append("--start-stage-max must be between 1 and --stages")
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
