import math
import random
import unittest

from game import settings as S
from game.action import Action
from game.terrain import Terrain
from game.world import LunarWorld


def hover_world(x=None, y=6.0, vx=0.0, vy=0.0, angle=0.0, angvel=0.0, seed=3):
    w = LunarWorld(seed)
    w.x = w.terrain.pad_x if x is None else x
    w.y, w.vx, w.vy, w.angle, w.angvel = y, vx, vy, angle, angvel
    return w


def drop_onto_pad(vy, vx=0.0, angle=0.0, dx=0.0, seed=3):
    """Put the lander just above the pad, moving as given, and run until something happens."""
    w = LunarWorld(seed)
    t = w.terrain
    w.x, w.vx, w.vy, w.angle, w.angvel = t.pad_x + dx, vx, vy, angle, 0.0
    w.y = t.pad_y - S.FOOT_Y + 0.05            # the feet are 0.05 above the pad
    for _ in range(40):
        if w.step(Action.NOOP).done:
            break
    return w


class TerrainTest(unittest.TestCase):
    def test_pad_is_flat_inside_the_world_and_heights_stay_in_range(self):
        for seed in range(40):
            t = LunarWorld(seed).terrain
            self.assertTrue(1 <= t.pad_first and t.pad_right < S.WIDTH)
            self.assertAlmostEqual(t.pad_right - t.pad_left, S.PAD_WIDTH)
            for x in (t.pad_left, t.pad_x, t.pad_right):
                self.assertAlmostEqual(t.height(x), t.pad_y)
            self.assertTrue(all(S.GROUND_MIN - 1e-9 <= h <= S.GROUND_MAX + 1e-9 for h in t.heights))

    def test_height_interpolates_and_clamps(self):
        t = Terrain([1.0, 3.0, 2.0] + [2.0] * 18, 5)
        self.assertAlmostEqual(t.height(0.5), 2.0)
        self.assertAlmostEqual(t.height(1.5), 2.5)
        self.assertAlmostEqual(t.height(-5.0), 1.0)
        self.assertAlmostEqual(t.height(99.0), t.heights[-1])

    def test_impact_prediction_of_a_free_fall(self):
        t = Terrain([1.0] * 21, 5)
        x, vy, when = t.predict_impact(10.0, 6.0, 1.0, 0.0)
        # feet at y - 0.7 = 5.3 above ground 1.0 -> falls 4.3 u: t = sqrt(2 * 4.3 / g)
        self.assertAlmostEqual(when, math.sqrt(2 * 4.3 / S.GRAVITY), delta=0.06)
        self.assertAlmostEqual(x, 10.0 + when, delta=0.06)
        self.assertAlmostEqual(vy, -S.GRAVITY * when, delta=0.15)
        self.assertEqual(t.predict_impact(10.0, 60.0, 0, 0)[2], 6.0)       # too high: horizon


class WorldTest(unittest.TestCase):
    def test_reset_is_reproducible_and_starts_high(self):
        a, b = LunarWorld(5), LunarWorld(5)
        self.assertEqual((a.x, a.vx, a.angle, a.terrain.heights), (b.x, b.vx, b.angle, b.terrain.heights))
        a.reset(9)
        b.reset(9)
        self.assertEqual((a.x, a.terrain.pad_x), (b.x, b.terrain.pad_x))
        self.assertEqual(a.y, S.START_Y)
        self.assertGreater(len({LunarWorld(s).terrain.pad_x for s in range(20)}), 5)

    def test_free_fall_follows_gravity(self):
        w = hover_world(y=10.0)
        for _ in range(50):                                   # one second
            w.step(Action.NOOP)
        self.assertAlmostEqual(w.vy, -S.GRAVITY, places=6)
        self.assertAlmostEqual(w.y, 10.0 - S.GRAVITY / 2, delta=0.05)
        self.assertAlmostEqual(w.vx, 0.0)

    def test_main_engine_pushes_along_the_up_axis(self):
        w = hover_world()
        w.step(Action.MAIN)
        self.assertAlmostEqual(w.vy, (S.MAIN_ACCEL - S.GRAVITY) * S.DT)
        tilted = hover_world(angle=0.5)                      # nose to the right -> pushed right
        tilted.step(Action.MAIN)
        self.assertGreater(tilted.vx, 0.0)
        self.assertAlmostEqual(tilted.vx / S.DT, S.MAIN_ACCEL * math.sin(0.5), delta=0.01)

    def test_rotation_thrusters_have_opposite_signs_and_cost_fuel(self):
        right, left = hover_world(), hover_world()
        right.step(Action.ROTATE_RIGHT)
        left.step(Action.ROTATE_LEFT)
        self.assertGreater(right.angvel, 0.0)
        self.assertAlmostEqual(left.angvel, -right.angvel)
        self.assertAlmostEqual(right.fuel_used, 0.1)
        w = hover_world()
        w.apply(True, True, True)                             # both -> torques cancel
        self.assertAlmostEqual(w.angvel, 0.0)

    def test_angular_speed_is_limited(self):
        w = hover_world(y=50.0)
        for _ in range(600):
            w.step(Action.ROTATE_RIGHT)
        self.assertLessEqual(w.angvel, S.MAX_ANGVEL + 1e-9)

    def test_a_gentle_landing_on_the_pad(self):
        w = drop_onto_pad(vy=-1.0)
        self.assertEqual((w.outcome, w.reason), ("landed", ""))
        self.assertGreater(w.landing_score(), 75.0)
        self.assertLessEqual(w.landing_score(), 100.0)

    def test_a_softer_landing_scores_higher(self):
        self.assertGreater(drop_onto_pad(vy=-0.2).landing_score(),
                           drop_onto_pad(vy=-1.4).landing_score())

    def test_fast_tilted_or_sideways_landings_crash(self):
        self.assertEqual(drop_onto_pad(vy=-3.0).reason, "hard")
        self.assertEqual(drop_onto_pad(vy=-1.0, angle=0.3).reason, "tilted")
        self.assertEqual(drop_onto_pad(vy=-1.0, vx=2.0).reason, "hard")
        for w in (drop_onto_pad(vy=-3.0), drop_onto_pad(vy=-1.0, angle=0.3)):
            self.assertEqual(w.outcome, "crash")
            self.assertEqual(w.landing_score(), 0.0)

    def test_missing_the_pad_crashes(self):
        w = drop_onto_pad(vy=-0.5, dx=S.PAD_WIDTH / 2 + 0.2)
        self.assertEqual((w.outcome, w.reason), ("crash", "off-pad"))

    def test_leaving_the_world_crashes(self):
        w = hover_world(x=S.WIDTH - 0.01, vx=3.0)
        for _ in range(10):
            w.step(Action.NOOP)
        self.assertEqual((w.outcome, w.reason), ("crash", "out"))

    def test_a_finished_flight_stays_finished(self):
        w = drop_onto_pad(vy=-3.0)
        frames, position = w.frames, (w.x, w.y)
        result = w.step(Action.MAIN)
        self.assertTrue(result.done and result.crashed)
        self.assertEqual((w.frames, (w.x, w.y)), (frames, position))

    def test_random_flights_always_end(self):
        rng = random.Random(0)
        for seed in range(10):
            w = LunarWorld(seed)
            for _ in range(S.FPS * 60):
                if w.step(rng.randrange(4)).done:
                    break
            self.assertTrue(w.done)


if __name__ == "__main__":
    unittest.main()
