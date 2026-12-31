import unittest

from game import settings as S
from game.pipe import Pipe
from game.world import FlappyWorld, overlap


def clear_pipes(world: FlappyWorld) -> None:
    """Replace the pipes with one that is far away, so only the bird's physics matters."""
    world.pipes = [Pipe(5000.0, 200.0)]


class PhysicsTest(unittest.TestCase):
    def test_gravity_accelerates_the_fall_up_to_the_speed_limit(self):
        w = FlappyWorld(0)
        clear_pipes(w)
        w.vy = 0.0
        w.advance(False)
        self.assertAlmostEqual(w.vy, S.GRAVITY)
        for _ in range(80):
            w.y = 100.0                                 # keep it in the air
            w.advance(False)
        self.assertEqual(w.vy, S.MAX_FALL_SPEED)

    def test_flap_sets_the_speed_instead_of_adding_to_it(self):
        w = FlappyWorld(0)
        clear_pipes(w)
        w.vy = 6.0
        w.advance(True)
        self.assertAlmostEqual(w.vy, S.FLAP_VELOCITY + S.GRAVITY)
        w.advance(True)
        self.assertAlmostEqual(w.vy, S.FLAP_VELOCITY + S.GRAVITY)

    def test_ceiling_stops_the_bird_without_killing_it(self):
        w = FlappyWorld(0)
        clear_pipes(w)
        w.y = 5.0
        for _ in range(60):
            result = w.advance(True)
            self.assertFalse(result.crashed)
        self.assertAlmostEqual(w.y, S.HIT_H / 2)

    def test_hitting_the_ground_kills(self):
        w = FlappyWorld(0)
        clear_pipes(w)
        crashed = False
        for _ in range(200):
            crashed = w.advance(False).crashed
            if crashed:
                break
        self.assertTrue(crashed)
        self.assertTrue(w.dead)
        self.assertGreaterEqual(w.bird_rect()[1] + S.HIT_H, S.GROUND_Y)

    def test_start_height_depends_on_the_seed_only(self):
        a, b, c = FlappyWorld(5), FlappyWorld(5), FlappyWorld(6)
        self.assertEqual(a.y, b.y)
        self.assertNotEqual(a.y, c.y)
        self.assertLessEqual(abs(a.y - S.START_Y), S.START_JITTER)


class PipeTest(unittest.TestCase):
    def test_colliding_with_a_pillar_kills(self):
        for bird_y, expected in ((100.0, True), (350.0, True), (300.0, False)):
            w = FlappyWorld(0)
            w.pipes = [Pipe(S.BIRD_X - 20.0, 300.0)]         # gap spans y 250..350
            w.y, w.vy = bird_y, 0.0
            self.assertEqual(w.advance(False).crashed or w.dead, expected, bird_y)

    def test_flying_through_the_gap_is_safe_and_scores_once(self):
        w = FlappyWorld(0)
        w.pipes = [Pipe(S.BIRD_X + 15.0, 250.0)]
        total = 0
        for _ in range(60):
            w.y, w.vy = 250.0, 0.0                           # hover in the middle of the gap
            result = w.advance(False)
            self.assertFalse(result.crashed)
            total += result.passed
        self.assertEqual(total, 1)
        self.assertEqual(w.score, 1)

    def test_pipes_are_evenly_spaced_and_gaps_stay_in_range(self):
        w = FlappyWorld(3)
        seen = {}
        for _ in range(900):
            w.y, w.vy = 200.0, 0.0
            w.advance(False)
            for p in w.pipes:
                seen[id(p)] = p
        pipes = sorted(seen.values(), key=lambda p: -p.x)    # newest first (largest x)
        xs = sorted(p.x for p in w.pipes)
        for a, b in zip(xs, xs[1:]):
            self.assertAlmostEqual(b - a, S.PIPE_SPACING)
        self.assertGreater(len(pipes), 5)
        for p in pipes:
            self.assertTrue(S.GAP_CENTER_MIN <= p.gap_center <= S.GAP_CENTER_MAX)

    def test_same_seed_gives_the_same_pipes(self):
        def layout(seed):
            w = FlappyWorld(seed)
            for _ in range(500):
                w.y, w.vy = 200.0, 0.0
                w.advance(False)
            return [(round(p.x, 3), round(p.gap_center, 6)) for p in w.pipes]

        self.assertEqual(layout(9), layout(9))
        self.assertNotEqual(layout(9), layout(10))

    def test_upcoming_pipes_skips_passed_ones(self):
        w = FlappyWorld(0)
        w.pipes = [Pipe(0.0, 200.0, passed=True), Pipe(100.0, 220.0), Pipe(270.0, 240.0)]
        self.assertEqual([p.gap_center for p in w.upcoming_pipes(2)], [220.0, 240.0])
        self.assertEqual(len(w.upcoming_pipes(5)), 2)


class OverlapTest(unittest.TestCase):
    def test_rectangles(self):
        self.assertTrue(overlap((0, 0, 10, 10), (5, 5, 10, 10)))
        self.assertFalse(overlap((0, 0, 10, 10), (10, 0, 5, 5)))     # touching edges
        self.assertFalse(overlap((0, 0, 10, 10), (20, 20, 5, 5)))


if __name__ == "__main__":
    unittest.main()
