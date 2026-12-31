"""Loads any saved agent: a DQN (TensorFlow) or a hybrid value-network + planner agent."""
from typing import Tuple

from learning.checkpoint import Checkpoint
from learning.checkpoint_meta import CheckpointMeta
from learning.q_agent import QAgent

ALGO = "td_breakout"


def is_hybrid(meta: CheckpointMeta) -> bool:
    return meta.extra.get("algo") == ALGO


def load_agent(path: str, depth: int = 0) -> Tuple[QAgent, CheckpointMeta]:
    """``depth`` > 0 overrides the planning depth of a hybrid agent (ignored for DQN files)."""
    weights, meta = Checkpoint.load(path)
    if is_hybrid(meta):
        from learning.hybrid_agent import HybridAgent
        from learning.planner import N_FEATURES, PlanConfig
        from learning.value_net import ValueNet
        info = meta.extra
        net = ValueNet(N_FEATURES, info.get("hidden", [64, 64]), weights=weights)
        plan = PlanConfig.from_dict(info.get("plan", {}))
        return HybridAgent(net, depth or int(info.get("depth", 1)), plan, meta.env.lives), meta
    from learning.agent import DQNAgent
    from learning.tf_runtime import TFRuntime
    TFRuntime.configure()
    return DQNAgent.from_checkpoint(path)
