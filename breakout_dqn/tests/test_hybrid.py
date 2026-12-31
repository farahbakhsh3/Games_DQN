import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import fields

import numpy as np

import main
from game import settings as S
from game.action import Action
from game.breakout import Breakout
from game.env import BreakoutEnv, observe_game
from game.env_config import EnvConfig
from learning.hybrid_agent import HybridAgent
from learning.loader import load_agent
from learning.planner import (HIT, MISS, N_FEATURES, N_OFFSETS, OFFSETS, PlanConfig, candidate_backups,
                              direction_for, features, plan_values, rollout)
from learning.td_trainer import TDConfig, TDTrainer, play_greedy
from learning.value_net import ValueNet
from testing.evaluator import Evaluator


def flying(seed=1) -> Breakout:
    g = Breakout(seed)
    while g.serving:
        g.step(0)
    return g


class ControllerTest(unittest.TestCase):
    def test_moves_towards_the_goal_and_stops_on_it(self):
        g = flying()
        g.paddle_x = 100.0
        g.x, g.y, g.vx, g.vy = 300.0, 400.0, 0.0, 6.0          # lands at x = 300
        self.assertEqual(direction_for(g, 0.0, 2), 1)
        g.paddle_x = 300.0
        self.assertEqual(direction_for(g, 0.0, 2), 0)
        g.paddle_x = 400.0
        self.assertEqual(direction_for(g, 0.0, 2), -1)

    def test_offset_shifts_the_goal(self):
        g = flying()
        g.x, g.y, g.vx, g.vy = 300.0, 400.0, 0.0, 6.0
        g.paddle_x = 300.0
        self.assertEqual(direction_for(g, 0.85, 2), -1)        # ball should hit right of the centre
        self.assertEqual(direction_for(g, -0.85, 2), 1)


class RolloutTest(unittest.TestCase):
    def test_rollout_ends_at_the_next_hit_and_leaves_the_original_alone(self):
        g = flying()
        before = (g.x, g.y, g.score, g.steps)
        r = rollout(g, 0.0)
        self.assertEqual(r.end, HIT)
        self.assertEqual((g.x, g.y, g.score, g.steps), before)
        self.assertTrue(r.game.hits > g.hits)

    def test_different_offsets_give_different_afterstates(self):
        g = flying()
        xs = {round(rollout(g, o).game.vx, 3) for o in OFFSETS}
        self.assertGreaterEqual(len(xs), 4)

    def test_planning_is_exact_the_real_game_repeats_the_rollout(self):
        g = flying(3)
        r = rollout(g, 0.55)
        real = g.copy()
        while True:
            d = direction_for(real, 0.55, 2)
            ev = None
            for _ in range(2):
                ev = real.step(d)
                if ev.paddle_hit:
                    break
            if ev.paddle_hit:
                break
        self.assertEqual((real.x, real.y, real.vx, real.vy, real.score),
                         (r.game.x, r.game.y, r.game.vx, r.game.vy, r.game.score))

    def test_a_ball_nobody_can_reach_is_a_miss(self):
        g = flying()
        g.paddle_x = 40.0
        g.x, g.y, g.vx, g.vy = 450.0, 500.0, 0.0, 6.0
        self.assertEqual(rollout(g, 0.0).end, MISS)


class BackupTest(unittest.TestCase):
    def test_candidate_shapes_and_penalties(self):
        cfg = PlanConfig()
        g = flying()
        rewards, discounts, terminal, feats, nexts, ends = candidate_backups(g, cfg)
        self.assertEqual(rewards.shape, (N_OFFSETS,))
        self.assertEqual(feats.shape, (N_OFFSETS, N_FEATURES))
        self.assertTrue(((discounts > 0) & (discounts <= 1)).all())
        g.paddle_x = 40.0
        g.x, g.y, g.vx, g.vy = 450.0, 500.0, 0.0, 6.0
        rewards, _, terminal, _, _, ends = candidate_backups(g, cfg)
        self.assertTrue((terminal == 1).all() and (rewards <= -cfg.miss_penalty).all())

    def test_features_are_normalised(self):
        f = features(flying())
        self.assertEqual(f.shape, (N_FEATURES,))
        self.assertTrue((f >= -1.001).all() and (f <= 1.001).all())

    def test_value_of_points_makes_the_planner_prefer_scoring(self):
        net = ValueNet(N_FEATURES, [4], seed=0)
        net.W[-1][:] = 0.0
        net.b[-1][:] = 0.0                      # V = 0: only immediate points count
        g = flying(5)
        v = plan_values(net, PlanConfig(), g, 1)
        rewards = candidate_backups(g, PlanConfig())[0]
        self.assertTrue(np.allclose(v, rewards, atol=1e-6))

    def test_depth_two_values_have_the_right_shape(self):
        net = ValueNet(N_FEATURES, [8], seed=0)
        g = flying(2)
        self.assertEqual(plan_values(net, PlanConfig(), g, 2).shape, (N_OFFSETS,))


class AgentTest(unittest.TestCase):
    def test_agent_plays_through_the_normal_evaluator_without_losing_lives_quickly(self):
        agent = HybridAgent(ValueNet(N_FEATURES, [8], seed=0), 1)
        results = Evaluator(EnvConfig()).evaluate(agent, 2, 5, 400)
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertGreater(r.score, 0)
            self.assertFalse(r.crashed)

    def test_q_values_have_one_best_action(self):
        agent = HybridAgent(ValueNet(N_FEATURES, [8], seed=0), 1)
        env = BreakoutEnv(seed=1)
        obs = env.reset(1)
        for _ in range(40):
            obs = env.step(0)[0]
        q = agent.q_values(obs[None])
        self.assertEqual(q.shape, (1, Action.count()))
        self.assertEqual(int((q > 0).sum()), 1)

    def test_weights_round_trip(self):
        agent = HybridAgent(ValueNet(N_FEATURES, [8], seed=3), 1)
        other = HybridAgent(ValueNet(N_FEATURES, [8], seed=4), 1)
        other.set_weights(agent.get_weights())
        x = np.random.RandomState(0).randn(5, N_FEATURES).astype(np.float32)
        np.testing.assert_allclose(agent.net.value(x), other.net.value(x), rtol=1e-5)


class TrainerTest(unittest.TestCase):
    def small(self, d, **kw):
        base = dict(out_dir=d, epochs=600, warmup_epochs=100, buffer_size=1000, batch_size=32,
                    eval_every=300, log_every=300, eval_episodes=2, eval_max_steps=200, quiet=True,
                    hidden=[8], eps_decay_epochs=300, target_every=50)
        base.update(kw)
        return TDConfig(**base)

    def test_short_run_writes_loadable_checkpoints_and_logs(self):
        with tempfile.TemporaryDirectory() as d:
            result = TDTrainer(self.small(d)).run()
            self.assertEqual(result["epochs"], 600)
            for name in ("best.npz", "last.npz", "train_log.csv", "eval_log.csv"):
                self.assertTrue(os.path.exists(os.path.join(d, name)), name)
            agent, meta = load_agent(os.path.join(d, "best.npz"))
            self.assertIsInstance(agent, HybridAgent)
            self.assertEqual(agent.depth, 1)
            self.assertEqual(load_agent(os.path.join(d, "best.npz"), depth=2)[0].depth, 2)
            self.assertEqual(meta.env.lives, S.LIVES)

    def test_training_improves_the_value_estimates_of_a_trivial_world(self):
        with tempfile.TemporaryDirectory() as d:
            t = TDTrainer(self.small(d, epochs=1500, warmup_epochs=200, eval_every=10 ** 9))
            t.run()
            x = features(flying(7))
            self.assertTrue(np.isfinite(t.net.value(x[None])).all())
            self.assertGreater(float(t.net.value(x[None])[0]), -1.0)     # starting states are worth points

    def test_resume_continues_the_epoch_counter(self):
        with tempfile.TemporaryDirectory() as d:
            TDTrainer(self.small(d)).run()
            t = TDTrainer(self.small(d, resume=os.path.join(d, "last.npz"), out_dir=d + "/b"))
            self.assertEqual(t.epochs, 600)
            t.train_log.close()
            t.eval_log.close()

    def test_invalid_config_is_rejected(self):
        for bad in (dict(depth=3), dict(epochs=0), dict(gamma_step=0.0), dict(lr=-1.0), dict(hidden=[])):
            with self.assertRaises(ValueError):
                TDConfig(**bad).validate()

    def test_play_greedy_is_deterministic(self):
        net = ValueNet(N_FEATURES, [8], seed=0)
        a = play_greedy(net, PlanConfig(), 2, 7, 300)
        b = play_greedy(net, PlanConfig(), 2, 7, 300)
        self.assertEqual([r.score for r in a], [r.score for r in b])


class CliTest(unittest.TestCase):
    def test_every_td_field_has_help(self):
        for f in fields(TDConfig):
            self.assertIn(f.name, main.TD_HELP, f.name)

    def test_td_then_test_then_select_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            argv = ["td", "--out-dir", d, "--epochs", "400", "--warmup-epochs", "50", "--hidden", "8",
                    "--buffer-size", "500", "--batch-size", "32", "--eval-every", "200",
                    "--log-every", "200", "--eval-episodes", "2", "--eval-max-steps", "150", "--quiet"]
            self.assertEqual(main.main(argv), 0)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main.main(["test", "--model", os.path.join(d, "best.npz"), "--episodes", "2",
                                  "--max-steps", "150", "--depth", "1"])
            self.assertEqual(code, 0)
            self.assertIn("score  mean", out.getvalue())
            out = io.StringIO()
            with redirect_stdout(out):
                code = main.main(["select", "--dir", d, "--episodes", "2", "--max-steps", "100",
                                  "--output", os.path.join(d, "sel.npz")])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.exists(os.path.join(d, "sel.npz")))

    def test_bad_td_values_exit_with_2(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main.main(["td", "--depth", "5"]), 2)
            self.assertEqual(main.main(["test", "--model", "nope.npz"]), 2)


if __name__ == "__main__":
    unittest.main()
