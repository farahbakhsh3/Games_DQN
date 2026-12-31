import unittest

import numpy as np

from learning.nstep import NStepAccumulator
from learning.replay_buffer import ReplayBuffer
from learning.schedules import LinearSchedule
from learning.sum_tree import SumTree
from learning.transition import Transition


class NStepAccumulatorTest(unittest.TestCase):
    def test_three_step_returns_and_episode_flush(self):
        acc = NStepAccumulator(3, 0.5)
        out = []
        for k in range(5):
            out += acc.add(k, 0, 1.0, k + 1, False, False)
        out += acc.add(5, 0, 1.0, 6, True, False)
        self.assertEqual(out, [
            Transition(0, 0, 1.75, 3, 0.0, 0.125),
            Transition(1, 0, 1.75, 4, 0.0, 0.125),
            Transition(2, 0, 1.75, 5, 0.0, 0.125),
            Transition(3, 0, 1.75, 6, 1.0, 0.125),
            Transition(4, 0, 1.5, 6, 1.0, 0.25),
            Transition(5, 0, 1.0, 6, 1.0, 0.5),
        ])

    def test_truncation_keeps_done_at_zero(self):
        acc = NStepAccumulator(2, 0.9)
        acc.add(0, 0, 1.0, 1, False, False)
        out = acc.add(1, 0, 1.0, 2, False, True)
        self.assertEqual([t.done for t in out], [0.0, 0.0])
        self.assertEqual(len(out), 2)

    def test_one_step_is_plain_td(self):
        acc = NStepAccumulator(1, 0.99)
        (t,) = acc.add("s", 2, 0.7, "s2", False, False)
        self.assertEqual((t.reward, t.discount, t.done), (0.7, 0.99, 0.0))


class SumTreeTest(unittest.TestCase):
    def test_capacity_is_a_power_of_two(self):
        self.assertEqual(SumTree.round_up(200_000), 262_144)
        self.assertEqual(SumTree(5).capacity, 8)

    def test_total_and_proportional_find(self):
        tree = SumTree(8)
        for i, v in enumerate([1, 2, 3, 4, 0, 0, 0, 0]):
            tree.set(i, v)
        self.assertEqual(tree.total, 10)
        self.assertEqual(list(tree.find([0.0, 0.99, 1.0, 2.99, 3.0, 5.99, 6.0, 9.99])),
                         [0, 0, 1, 1, 2, 2, 3, 3])

    def test_set_many_matches_set(self):
        a, b = SumTree(16), SumTree(16)
        values = np.arange(1, 17, dtype=np.float64)
        for i, v in enumerate(values):
            a.set(i, v)
        b.set_many(np.arange(16), values)
        self.assertEqual(a.total, b.total)
        self.assertTrue(np.array_equal(a.get(np.arange(16)), b.get(np.arange(16))))
        a.set(3, 100.0)
        b.set_many([3], [100.0])
        self.assertEqual(a.total, b.total)


class ReplayBufferTest(unittest.TestCase):
    @staticmethod
    def _fill(buf, n):
        for k in range(n):
            buf.add(Transition(np.full(2, k, np.float32), k % 3, 1.0,
                               np.full(2, k + 1, np.float32), 0.0, 0.9))

    def test_uniform_sampling_shapes(self):
        buf = ReplayBuffer(100, 2, prioritized=False, seed=1)
        self._fill(buf, 50)
        batch = buf.sample(16)
        self.assertEqual(batch.obs.shape, (16, 2))
        self.assertEqual(batch.next_obs.shape, (16, 2))
        self.assertEqual(batch.act.dtype, np.int64)
        self.assertTrue(np.all(batch.weights == 1.0))
        self.assertTrue(np.all(batch.idx < 50))

    def test_circular_overwrite(self):
        buf = ReplayBuffer(8, 2, prioritized=False)
        self._fill(buf, 20)
        self.assertEqual(len(buf), 8)
        self.assertEqual(sorted(buf.obs[:, 0]), list(range(12, 20)))

    def test_prioritized_sampling_prefers_high_td_error(self):
        buf = ReplayBuffer(128, 2, prioritized=True, seed=3)
        self._fill(buf, 100)
        buf.update_priorities(np.array([5, 6]), np.array([100.0, 100.0]))
        counts = np.zeros(100)
        for _ in range(100):
            np.add.at(counts, buf.sample(32).idx, 1)      # += would count repeated indices once
        self.assertGreater(counts[[5, 6]].min(), 5 * counts[10:].mean())

    def test_importance_weights_are_normalised(self):
        buf = ReplayBuffer(64, 2, prioritized=True, seed=0)
        self._fill(buf, 40)
        buf.update_priorities(np.arange(40), np.linspace(0.1, 5, 40))
        w = buf.sample(32, beta=0.7).weights
        self.assertAlmostEqual(float(w.max()), 1.0, places=5)
        self.assertTrue(np.all(w > 0))


class LinearScheduleTest(unittest.TestCase):
    def test_values(self):
        s = LinearSchedule(1.0, 0.0, 100, offset=1000)
        self.assertEqual(s(0), 1.0)                     # before the start: clamped
        self.assertEqual(s(1000), 1.0)
        self.assertAlmostEqual(s(1050), 0.5)
        self.assertEqual(s(5000), 0.0)


if __name__ == "__main__":
    unittest.main()
