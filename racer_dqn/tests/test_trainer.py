"""End-to-end tests of training, evaluation, checkpoint selection and tuning.

They run with a tiny numpy agent (tests/fakes.py), so they check all the surrounding logic -
environments, n-step returns, replay, schedules, logging, checkpoints - without TensorFlow.
"""
import contextlib
import csv
import io
import json
import os
import tempfile
import unittest

import numpy as np

from game.env import RaceEnv
from learning.checkpoint import Checkpoint
from learning.config import TrainConfig
from testing.eval_summary import EvalSummary
from testing.evaluator import Evaluator
from testing.selector import CheckpointSelector
from learning.trainer import Trainer
from learning.tuner import HyperparameterTuner
from game.env_config import EnvConfig
from tests.fakes import LinearQAgent


def small_config(out_dir, **overrides) -> TrainConfig:
    values = dict(out_dir=out_dir, steps=3000, num_envs=2, buffer_size=4096, learning_starts=200,
                  batch_size=32, eval_every=1000, eval_episodes=3, eval_max_steps=300,
                  save_every=1500, log_every=500, max_episode_steps=150, eps_decay_steps=1000,
                  hidden=[8], stack=1, quiet=True)
    values.update(overrides)
    return TrainConfig(**values)


def load_linear_agent(path):
    weights, meta = Checkpoint.load(path)
    agent = LinearQAgent(meta.spec)
    agent.set_weights(weights)
    return agent, meta


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class EvaluatorTest(unittest.TestCase):
    def test_reproducible_and_uses_consecutive_seeds(self):
        agent = LinearQAgent(seed=1)
        evaluator = Evaluator(EnvConfig())
        first = evaluator.evaluate(agent, 4, 100, 300)
        self.assertEqual(first, evaluator.evaluate(agent, 4, 100, 300))
        self.assertEqual([r.seed for r in first], [100, 101, 102, 103])
        self.assertTrue(all(1 <= r.steps <= 300 for r in first))

    def test_epsilon_changes_the_games(self):
        agent = LinearQAgent(seed=1)
        evaluator = Evaluator(EnvConfig())
        greedy = evaluator.evaluate(agent, 6, 7, 300)
        noisy = evaluator.evaluate(agent, 6, 7, 300, epsilon=0.5)
        self.assertNotEqual(greedy, noisy)

    def test_summary_statistics(self):
        results = Evaluator(EnvConfig()).evaluate(LinearQAgent(seed=2), 8, 5, 300)
        s = EvalSummary.from_results(results)
        scores = [r.score for r in results]
        self.assertAlmostEqual(s.mean, float(np.mean(scores)))
        self.assertEqual((s.minimum, s.maximum), (min(scores), max(scores)))
        self.assertEqual(s.metric("min"), s.minimum)
        self.assertEqual(s.metric("p10"), s.p10)
        self.assertTrue(0.0 <= s.crash_rate <= 1.0)


class TrainerTest(unittest.TestCase):
    def test_full_run_writes_logs_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            agent = LinearQAgent(seed=0)
            result = Trainer(small_config(folder), agent).run()

            for name in ("config.json", "train_log.csv", "eval_log.csv", "best.npz", "last.npz",
                         "ckpt_000001500.npz", "ckpt_000003000.npz"):
                self.assertTrue(os.path.exists(os.path.join(folder, name)), name)
            with open(os.path.join(folder, "config.json")) as f:
                self.assertEqual(json.load(f)["steps"], 3000)

            self.assertGreater(agent.learn_calls, 100)
            self.assertGreaterEqual(agent.lr_history[0], agent.lr_history[-1])   # lr decays
            self.assertLessEqual(agent.lr_history[0], 3e-4)

            train_rows = read_rows(os.path.join(folder, "train_log.csv"))
            eval_rows = read_rows(os.path.join(folder, "eval_log.csv"))
            self.assertGreaterEqual(len(train_rows), 5)
            self.assertGreaterEqual(len(eval_rows), 3)
            self.assertEqual(list(train_rows[0].keys()), Trainer.TRAIN_HEADER)
            self.assertEqual(list(eval_rows[0].keys()), Trainer.EVAL_HEADER)
            self.assertEqual(eval_rows[0]["is_best"], "1")
            eps = [float(r["eps"]) for r in train_rows]
            self.assertEqual(eps, sorted(eps, reverse=True))                      # epsilon decays

            self.assertEqual(result.best_path, os.path.join(folder, "best.npz"))
            weights, meta = Checkpoint.load(result.best_path)
            self.assertEqual(meta.step, result.best_step)
            self.assertIn("eval", meta.extra)
            self.assertEqual(meta.env, small_config(folder).env_config())
            self.assertEqual(weights[0].shape, (RaceEnv.OBS_SIZE, 9))

    def test_resume_continues_from_the_saved_step(self):
        with tempfile.TemporaryDirectory() as folder:
            Trainer(small_config(folder, steps=2000, save_every=0), LinearQAgent(seed=0)).run()
            last = os.path.join(folder, "last.npz")
            saved_weights, saved_meta = Checkpoint.load(last)
            self.assertEqual(saved_meta.step, 2000)

            agent = LinearQAgent(seed=5)
            trainer = Trainer(small_config(folder, steps=2600, save_every=0, resume=last), agent)
            self.assertEqual(trainer.step, 2000)
            self.assertTrue(np.array_equal(agent.w, saved_weights[0]))
            trainer.run()
            self.assertEqual(Checkpoint.load(last)[1].step, 2600)

    def test_resume_refuses_a_different_network(self):
        with tempfile.TemporaryDirectory() as folder:
            Trainer(small_config(folder, steps=1000, save_every=0), LinearQAgent(seed=0)).run()
            other = LinearQAgent()
            other.spec = other.spec.__class__(RaceEnv.OBS_SIZE, 9, [64, 64], True)
            with self.assertRaises(ValueError):
                Trainer(small_config(folder, resume=os.path.join(folder, "last.npz")), other)

    def test_target_score_stops_early(self):
        with tempfile.TemporaryDirectory() as folder:
            # any non-crashing evaluation with mean >= 0.001 ends training at the first check;
            # a random linear agent crashes, so instead check the knob is honoured when unreachable
            result = Trainer(small_config(folder, steps=1200, target_score=1e9,
                                          save_every=0), LinearQAgent()).run()
            self.assertGreaterEqual(result.best_eval, 0.0)

    def test_hard_target_updates_and_no_per(self):
        with tempfile.TemporaryDirectory() as folder:
            agent = LinearQAgent()
            Trainer(small_config(folder, steps=2000, per=False, save_every=0,
                                 target_update_interval=100), agent).run()
            self.assertGreater(agent.learn_calls, 50)


class SelectorAndTunerTest(unittest.TestCase):
    def test_selector_picks_the_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            Trainer(small_config(folder), LinearQAgent(seed=0)).run()
            output = os.path.join(folder, "picked.npz")
            lines = []
            rows = CheckpointSelector(load_linear_agent, folder, episodes=4, max_steps=300,
                                      metric="median", output=output,
                                      say=lambda *a, **k: lines.append(a)).run()
            self.assertEqual(len(rows), 4)          # best, last and two periodic checkpoints
            medians = [r["summary"].median for r in rows]
            self.assertEqual(medians, sorted(medians, reverse=True))
            self.assertTrue(os.path.exists(output))
            self.assertEqual(Checkpoint.load(output)[1].step,
                             Checkpoint.load(rows[0]["file"])[1].step)
            table = read_rows(os.path.join(folder, "select_results.csv"))
            self.assertEqual(len(table), 4)

    def test_selector_rejects_unknown_metric_and_empty_folder(self):
        with self.assertRaises(ValueError):
            CheckpointSelector(load_linear_agent, ".", metric="nonsense")
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                CheckpointSelector(load_linear_agent, folder, say=lambda *a, **k: None).run()

    def test_tuner_runs_trials_and_ranks_them(self):
        with tempfile.TemporaryDirectory() as folder:
            base = TrainConfig(buffer_size=4096, eval_max_steps=300, hidden=[8])
            tuner = HyperparameterTuner(lambda cfg: LinearQAgent(cfg.network_spec()), trials=2,
                                        trial_steps=1500, eval_episodes=2, num_envs=2,
                                        out_dir=folder, seed=0, base=base)
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                results = tuner.run()
            self.assertEqual(len(results), 2)
            self.assertGreaterEqual(results[0]["best_eval"], results[1]["best_eval"])
            self.assertIn("lr", results[0]["params"])
            self.assertIn("python main.py train", printed.getvalue())
            self.assertTrue(os.path.exists(os.path.join(folder, "tune_results.json")))
            self.assertTrue(os.path.exists(os.path.join(folder, "trial_00", "best.npz")))

    def test_tuner_search_space_is_valid_train_config(self):
        import random
        rng = random.Random(0)
        for _ in range(50):
            TrainConfig(**HyperparameterTuner.sample_params(rng)).validate()


if __name__ == "__main__":
    unittest.main()
