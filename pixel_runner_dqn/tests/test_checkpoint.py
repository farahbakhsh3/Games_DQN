import json
import os
import tempfile
import unittest

import numpy as np

from rl.checkpoint import Checkpoint
from rl.checkpoint_meta import CheckpointMeta
from rl.network_spec import NetworkSpec
from runner.env_config import EnvConfig
from runner.reward import RewardConfig


class CheckpointTest(unittest.TestCase):
    def test_round_trip(self):
        weights = [np.random.default_rng(0).random((15, 8)).astype(np.float32),
                   np.zeros(8, np.float32)]
        meta = CheckpointMeta(1234, NetworkSpec(15, 3, [8], False),
                              EnvConfig(2, RewardConfig(0.2, 2.0, 7.0, 0.1)),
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

    def test_reads_files_written_by_the_old_single_file_version(self):
        """dqn_tf.py stored ``arch`` + a flat ``env``; those models must stay usable."""
        legacy_meta = {
            "arch": {"obs_dim": 15, "n_actions": 3, "hidden": [256, 256], "dueling": True},
            "env": {"frame_skip": 3, "alive_reward": 0.1, "pass_reward": 1.0,
                    "death_penalty": 5.0, "jump_penalty": 0.02},
            "step": 250000, "extra": {"eval": {"mean": 900.0}}}
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "legacy.npz")
            with open(path, "wb") as f:
                np.savez(f, w0=np.ones((15, 256), np.float32), w1=np.zeros(256, np.float32),
                         meta=np.array(json.dumps(legacy_meta)))
            weights, meta = Checkpoint.load(path)
        self.assertEqual(len(weights), 2)
        self.assertEqual(meta.step, 250000)
        self.assertEqual(meta.spec, NetworkSpec(15, 3, [256, 256], True))
        self.assertEqual(meta.env, EnvConfig(3, RewardConfig(0.1, 1.0, 5.0, 0.02)))
        self.assertEqual(meta.extra["eval"]["mean"], 900.0)


if __name__ == "__main__":
    unittest.main()
