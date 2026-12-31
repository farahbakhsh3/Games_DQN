import os
import tempfile
import unittest

import numpy as np

from learning.checkpoint import Checkpoint
from learning.checkpoint_meta import CheckpointMeta
from learning.network_spec import NetworkSpec
from game.env_config import EnvConfig
from game.reward import RewardConfig


class CheckpointTest(unittest.TestCase):
    def test_round_trip(self):
        weights = [np.random.default_rng(0).random((16, 8)).astype(np.float32),
                   np.zeros(8, np.float32)]
        meta = CheckpointMeta(1234, NetworkSpec(119, 3, [8], False),
                              EnvConfig(RewardConfig(2.0, 4.0, 0.2, 3.0, 0.1, 0.01), lives=5, frame_skip=3),
                              {"eval": {"mean": 1.5}})
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.npz")
            Checkpoint.save(path, weights, meta)
            self.assertFalse(os.path.exists(path + ".tmp"))     # the atomic rename finished
            loaded_weights, loaded_meta = Checkpoint.load(path)
        self.assertEqual(len(loaded_weights), 2)
        for a, b in zip(weights, loaded_weights):
            self.assertTrue(np.array_equal(a, b))
        self.assertEqual(loaded_meta, meta)


if __name__ == "__main__":
    unittest.main()
