"""Rules of the race (no TensorFlow, no pygame)."""
import unittest

from game import settings as S
from game.action import Action
from game.track import Track
from game.world import Car, RaceWorld, weather_for


def empty_world(seed=1, **kw) -> RaceWorld:
    w = RaceWorld(seed, **kw)
    w.cars = []
    w._cursor = 1e9                     # no new traffic
    return w


class ActionTest(unittest.TestCase):
    def test_encode_decode_round_trip(self):
        self.assertEqual(Action.count(), 9)
        seen = set()
        for steer in (-1, 0, 1):
            for pedal in (-1, 0, 1):
                a = Action.encode(steer, pedal)
                self.assertEqual(a.decode(), (steer, pedal))
                seen.add(int(a))
        self.assertEqual(seen, set(range(9)))


class TrackTest(unittest.TestCase):
    def test_deterministic_and_bounded(self):
        a, b = Track(5), Track(5)
        for s in range(0, 5000, 37):
            self.assertEqual(a.curvature(s), b.curvature(s))
            self.assertLessEqual(abs(a.curvature(s)), 1.0)
        self.assertNotEqual([Track(1).curvature(s) for s in range(0, 3000, 50)],
                            [Track(2).curvature(s) for s in range(0, 3000, 50)])


class WeatherTest(unittest.TestCase):
    def test_plan_and_extension(self):
        self.assertEqual(weather_for(1).name, S.WEATHER_PLAN[0][0])
        self.assertLess(weather_for(5).light, weather_for(1).light)       # night is dark
        self.assertLess(weather_for(3).visibility, 1.0)                   # fog
        self.assertTrue(weather_for(20).name)                             # beyond the plan


class WorldRulesTest(unittest.TestCase):
    def test_gas_accelerates_brake_stops(self):
        w = empty_world()
        for _ in range(60):
            w.step(0, 1)
        self.assertGreater(w.v, 20)
        for _ in range(120):
            w.step(0, -1)
        self.assertEqual(w.v, 0.0)

    def test_overtake_counts_once(self):
        w = empty_world()
        w.v, w.x = 40.0, -1.5                                   # centre of lane 1
        w.cars = [Car(w.s + 12, 2, 10.0, 0)]
        total = sum(w.step(0, 0).overtaken for _ in range(90))
        self.assertEqual((total, w.progress, w.score), (1, 1, 1))
        self.assertEqual(w.crashes, 0)

    def test_being_passed_costs_a_point(self):
        w = empty_world()
        w.v, w.x = 5.0, -1.5
        w.progress = 3
        w.cars = [Car(w.s - 10, 2, 40.0, 0, behind=True)]
        passed = sum(w.step(0, 0).passed_by for _ in range(60))
        self.assertEqual(passed, 1)
        self.assertEqual(w.progress, 2)

    def test_crash_drops_speed_and_protects(self):
        w = empty_world()
        w.v, w.x = 50.0, -1.5
        w.cars = [Car(w.s + 6, 1, 20.0, 0)]
        crashed = False
        for _ in range(10):
            crashed = w.step(0, 0).crashed or crashed
        self.assertTrue(crashed)
        self.assertEqual(w.crashes, 1)
        self.assertLessEqual(w.v, 0.25 * 20.0 + 1e-6 + 1.0)
        self.assertGreater(w.invulnerable, 0)
        self.assertFalse(w.done)                                  # a crash does not end the race
        self.assertFalse(w.cars)                                  # the other car is removed

    def test_wall_is_one_crash_not_one_per_frame(self):
        w = empty_world()
        w.v, w.x = 30.0, S.WALL - 0.1
        for _ in range(20):
            w.step(1, 1)
        self.assertEqual(w.crashes, 1)
        self.assertLessEqual(abs(w.x), S.WALL)

    def test_offroad_slows_down(self):
        w = empty_world()
        w.x, w.v = S.ROAD_HALF + 1.0, 50.0
        w.step(0, 1)
        self.assertTrue(w.offroad)
        self.assertLess(w.v, 50.0)

    def test_stage_clear_resets_timer_and_advances(self):
        w = empty_world()
        w.progress = w.quota - 1
        w.v, w.x = 30.0, -1.5
        w.stage_time = 20.0
        w.cars = [Car(w.s + 6, 2, 5.0, 0)]
        results = [w.step(0, 0) for _ in range(30)]
        self.assertTrue(any(r.stage_cleared for r in results))
        self.assertEqual((w.stage, w.progress), (2, 0))
        self.assertGreater(w.stage_time, 20.0)                      # new stage, new time

    def test_game_over_when_time_runs_out(self):
        w = empty_world()
        w.stage_time = 0.1
        result = None
        for _ in range(10):
            result = w.step(0, 0)
        self.assertTrue(result.done and w.done)
        self.assertEqual(w.outcome, "game over")
        self.assertFalse(w.finished)
        self.assertTrue(w.step(0, 1).done)                         # stays done

    def test_finish_after_last_stage(self):
        w = empty_world(stages=2, start_stage=2)
        w.progress = w.quota - 1
        w.v, w.x = 30.0, -1.5
        w.cars = [Car(w.s + 6, 2, 5.0, 0)]
        for _ in range(30):
            w.step(0, 0)
        self.assertTrue(w.finished)

    def test_quota_grows_and_traffic_gets_denser(self):
        w = RaceWorld(1)
        q1, sp1 = w.quota, w.spacing
        w.stage = 6
        self.assertGreater(w.quota, q1)
        self.assertLess(w.spacing, sp1)

    def test_same_seed_same_race(self):
        def run(seed):
            w = RaceWorld(seed)
            for i in range(300):
                w.step((i // 20) % 3 - 1, 1)
            return (round(w.s, 6), round(w.x, 6), w.score, w.crashes)
        self.assertEqual(run(4), run(4))

    def test_traffic_never_overlaps_in_a_lane(self):
        w = RaceWorld(3)
        for i in range(600):
            w.step(0, 1)
            for lane in range(S.LANES):
                cars = sorted(c.s for c in w.cars if c.lane == lane)
                for a, b in zip(cars, cars[1:]):
                    self.assertGreaterEqual(b - a, S.CAR_LENGTH * 0.9)


if __name__ == "__main__":
    unittest.main()
