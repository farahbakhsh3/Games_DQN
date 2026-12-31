"""Loads any saved agent: a DQN (TensorFlow) or a hybrid n-tuple + search agent."""
from typing import Tuple

from learning.checkpoint import Checkpoint
from learning.checkpoint_meta import CheckpointMeta
from learning.q_agent import QAgent

DEFAULT_DEPTH = 2


def is_ntuple(meta: CheckpointMeta) -> bool:
    return meta.extra.get("algo") == "ntuple"


def load_agent(path: str, depth: int = 0) -> Tuple[QAgent, CheckpointMeta]:
    """``depth`` > 0 overrides the search depth of a hybrid agent (ignored for DQN files)."""
    weights, meta = Checkpoint.load(path)
    if is_ntuple(meta):
        from learning.hybrid_agent import HybridAgent
        agent = HybridAgent(depth=depth or int(meta.extra.get("depth", DEFAULT_DEPTH)))
        agent.set_weights(weights)
        return agent, meta
    from learning.agent import DQNAgent
    from learning.tf_runtime import TFRuntime
    TFRuntime.configure()
    return DQNAgent.from_checkpoint(path)
