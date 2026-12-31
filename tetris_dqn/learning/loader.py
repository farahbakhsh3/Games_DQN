"""Loads any saved agent: a DQN (TensorFlow) or a hybrid value-network + search agent."""
from typing import Tuple

from learning.checkpoint import Checkpoint
from learning.checkpoint_meta import CheckpointMeta
from learning.q_agent import QAgent

DEFAULT_DEPTH = 2


def is_hybrid(meta: CheckpointMeta) -> bool:
    return meta.extra.get("algo") == "td_tetris"


def load_agent(path: str, depth: int = 0) -> Tuple[QAgent, CheckpointMeta]:
    """``depth`` > 0 overrides the search depth of a hybrid agent (ignored for DQN files)."""
    weights, meta = Checkpoint.load(path)
    if is_hybrid(meta):
        from game.afterstate import FEATURES
        from learning.hybrid_agent import HybridAgent
        from learning.search import SearchConfig
        from learning.value_net import ValueNet
        info = meta.extra
        search = SearchConfig(float(info.get("gamma", 0.99)), float(info.get("line_reward", 1.0)),
                              float(info.get("survive_reward", 0.1)),
                              float(info.get("game_over_penalty", 2.0)))
        net = ValueNet(FEATURES, info.get("hidden", [32]), weights=weights)
        return HybridAgent(net, depth or int(info.get("depth", DEFAULT_DEPTH)), search), meta
    from learning.agent import DQNAgent
    from learning.tf_runtime import TFRuntime
    TFRuntime.configure()
    return DQNAgent.from_checkpoint(path)
