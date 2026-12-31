from dataclasses import dataclass, field
from typing import List


@dataclass
class NetworkSpec:
    """Shape of the Q-network (stored inside every checkpoint)."""

    obs_dim: int
    n_actions: int
    hidden: List[int] = field(default_factory=lambda: [256, 256])
    dueling: bool = True

    def to_dict(self) -> dict:
        return {"obs_dim": int(self.obs_dim), "n_actions": int(self.n_actions),
                "hidden": [int(h) for h in self.hidden], "dueling": bool(self.dueling)}

    @classmethod
    def from_dict(cls, data: dict) -> "NetworkSpec":
        return cls(int(data["obs_dim"]), int(data["n_actions"]),
                   [int(h) for h in data["hidden"]], bool(data["dueling"]))
