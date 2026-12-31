import json
from dataclasses import dataclass, field

from learning.network_spec import NetworkSpec
from game.env_config import EnvConfig


@dataclass
class CheckpointMeta:
    """Everything needed to rebuild and use a saved agent without extra arguments."""

    step: int
    spec: NetworkSpec
    env: EnvConfig
    extra: dict = field(default_factory=dict)       # e.g. {"eval": {...}} for best.npz

    def to_json(self) -> str:
        return json.dumps({"step": int(self.step), "spec": self.spec.to_dict(),
                           "env": self.env.to_dict(), "extra": self.extra})

    @classmethod
    def from_json(cls, text: str) -> "CheckpointMeta":
        data = json.loads(text)
        # Older single-file version of the project called the network description "arch".
        spec = data["spec"] if "spec" in data else data["arch"]
        return cls(int(data["step"]), NetworkSpec.from_dict(spec),
                   EnvConfig.from_dict(data["env"]), data.get("extra", {}))
