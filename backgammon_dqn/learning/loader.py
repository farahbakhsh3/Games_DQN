"""Loads any saved agent: a DQN (TensorFlow) or a hybrid value-network agent."""
from typing import Tuple

from learning.checkpoint import Checkpoint
from learning.checkpoint_meta import CheckpointMeta
from learning.q_agent import QAgent

ALGO = "td_backgammon"


def is_hybrid(meta: CheckpointMeta) -> bool:
    return meta.extra.get("algo") == ALGO


def load_agent(path: str) -> Tuple[QAgent, CheckpointMeta]:
    weights, meta = Checkpoint.load(path)
    if is_hybrid(meta):
        from learning.features import N_FEATURES
        from learning.hybrid_agent import HybridAgent
        from learning.value_net import ValueNet
        net = ValueNet(N_FEATURES, meta.extra.get("hidden", [40]), weights=weights)
        return HybridAgent(net), meta
    from learning.agent import DQNAgent
    from learning.tf_runtime import TFRuntime
    TFRuntime.configure()
    return DQNAgent.from_checkpoint(path)
