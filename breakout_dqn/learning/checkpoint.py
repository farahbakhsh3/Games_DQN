import os
from typing import List, Tuple

import numpy as np

from learning.checkpoint_meta import CheckpointMeta


class Checkpoint:
    """Reads / writes agent weights as a single ``.npz`` file (weights + JSON metadata)."""

    @staticmethod
    def save(path: str, weights: List[np.ndarray], meta: CheckpointMeta, compress: bool = False) -> None:
        arrays = {f"w{i}": np.asarray(w) for i, w in enumerate(weights)}
        arrays["meta"] = np.array(meta.to_json())
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            (np.savez_compressed if compress else np.savez)(f, **arrays)
        os.replace(tmp, path)               # atomic: never leaves a half-written file

    @staticmethod
    def load(path: str) -> Tuple[List[np.ndarray], CheckpointMeta]:
        data = np.load(path, allow_pickle=False)
        meta = CheckpointMeta.from_json(str(data["meta"]))
        count = len([k for k in data.files if k[0] == "w" and k[1:].isdigit()])
        weights = [data[f"w{i}"] for i in range(count)]
        return weights, meta
