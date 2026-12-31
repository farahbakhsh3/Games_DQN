import unittest

from runner.constants import GROUND, MAX_SPEED, PLAYER_X, START_SPEED
from runner.hitbox import HitBox
from runner.obstacle import Obstacle
from runner.obstacle_kind import (ALL_KINDS, CRATE_1, CRATE_2, CRATE_3, DRONE, GROUND_KINDS,
                                  TALL)
from runner.player import Player
from runner.sprite_data import (AIR_FRAME, DRONE_FRAMES, DUCK_FRAMES, RUN_FRAMES, size_of)
from runner.world import GameWorld


class SpriteGeometryTest(unittest.TestCase):
    """Hit-box sizes are derived from the pixel art; make sure they are what the game expects."""

    def test_player_sizes(self):
        self.assertEqual(Player.RUN_SIZE, (16, 17))
        self.assertEqual(Player.DUCK_SIZE, (19, 10))

    def test_all_player_frames_have_the_same_size(self):
        self.assertEqual({size_of(f) for f in RUN_FRAMES + (AIR_FRAME,)}, {(16, 17)})
        self.assertEqual({size_of(f) for f in DUCK_FRAMES}, {(19, 10)})

    def test_obstacle_sizes(self):
        self.assertEqual([(k.width, k.height) for k in GROUND_KINDS],
                         [(18, 18), (38, 18), (58, 18), (14, 32)])
        self.assertEqual((DRONE.width, DRONE.height), (20, 7))
        self.assertEqual({size_of(f) for f in DRONE_FRAMES}, {(20, 7)})
        self.assertEqual(len(ALL_KINDS), 5)
        self.assertEqual([k.name for k in (CRATE_1, CRATE_2, CRATE_3, TALL, DRONE)],
                         ["crate1", "crate2", "crate3", "tall", "drone"])


class HitBoxTest(unittest.TestCase):
    def test_overlap_and_touching_edges(self):
        a = HitBox(0, 0, 10, 10)
        self.assertTrue(a.intersects(HitBox(9, 9, 5, 5)))
        self.assertFalse(a.intersects(HitBox(10, 0, 5, 5)))     # sharing an edge is no hit
        self.assertFalse(a.intersects(HitBox(0, 10, 5, 5)))
        self.assertTrue(HitBox(9, 9, 5, 5).intersects(a))


class PlayerTest(unittest.TestCase):
    def test_jump_only_from_the_ground(self):
        p = Player()
        self.assertTrue(p.jump())
        p.update(False)
        self.assertFalse(p.jump())

    def test_jump_arc_returns_to_the_ground(self):
        p = Player()
        p.jump()
        peak, frames = GROUND, 0
        while not p.on_ground or frames == 0:
            p.update(False)
            peak = min(peak, p.y)
            frames += 1
            self.assertLess(frames, 200)
        self.assertEqual(p.y, GROUND)
        self.assertGreater(GROUND - peak, 40)           # a jump clears a 32 px tall crate

    def test_fast_fall_lands_sooner(self):
        def air_time(duck):
            p = Player()
            p.jump()
            frames = 0
            while True:
                p.update(duck)
                frames += 1
                if p.on_ground:
                    return frames
        self.assertLess(air_time(True), air_time(False))

    def test_duck_shrinks_the_hitbox_only_on_the_ground(self):
        p = Player()
        standing = p.hitbox()
        p.update(True)
        self.assertTrue(p.ducking)
        self.assertLess(p.hitbox().h, standing.h)
        p.update(False)
        self.assertFalse(p.ducking)
        p.jump()
        p.update(True)                                  # in the air: no ducking
        self.assertFalse(p.ducking)


class ObstacleTest(unittest.TestCase):
    def test_moves_left_and_ages(self):
        o = Obstacle(CRATE_1, 100, GROUND)
        o.update(6.0)
        self.assertEqual(o.x, 94.0)
        self.assertEqual(o.age, 1)
        self.assertEqual(o.right, 94 + CRATE_1.width)

    def test_hitbox_is_inset(self):
        box = Obstacle(TALL, 100, GROUND).hitbox()
        self.assertEqual(box, HitBox(103, GROUND - 32 + 3, 14 - 6, 32 - 6))


class GameWorldTest(unittest.TestCase):
    def test_same_seed_same_level(self):
        def layout(seed):
            w = GameWorld(seed)
            kinds = []
            for _ in range(1500):
                w.advance(False)
                kinds.extend(o.kind.name for o in w.obstacles if o.age == 1)
            return kinds
        self.assertEqual(layout(5), layout(5))
        self.assertNotEqual(layout(5), layout(6))

    def test_speed_grows_and_is_capped(self):
        w = GameWorld(0)
        self.assertEqual(w.speed, START_SPEED)
        for _ in range(6000):
            w.advance(False)
            if w.crashed:
                break
            self.assertLessEqual(w.speed, MAX_SPEED)
        self.assertGreater(w.speed, START_SPEED)

    def test_standing_still_eventually_crashes(self):
        w = GameWorld(1)
        for _ in range(3000):
            if w.advance(False).crashed:
                break
        self.assertTrue(w.crashed)

    def test_reset_restores_the_start_state(self):
        w = GameWorld(1)
        for _ in range(200):
            w.advance(False)
        w.reset()
        self.assertEqual((w.score, w.frames, w.speed, w.obstacles, w.crashed),
                         (0.0, 0, START_SPEED, [], False))

    def test_drones_appear_only_after_300_points(self):
        w = GameWorld(3)
        early, late = set(), set()
        for _ in range(8000):
            w.advance(False)
            for o in w.obstacles:
                (early if w.score <= 300 else late).add(o.kind.name)
            if w.crashed:
                w.obstacles.clear()
                w.crashed = False
        self.assertNotIn("drone", early)
        self.assertIn("drone", late)

    def test_ahead_ignores_obstacles_already_passed(self):
        w = GameWorld(0)
        w.obstacles = [Obstacle(CRATE_1, PLAYER_X - 40, GROUND), Obstacle(CRATE_2, 200, GROUND)]
        self.assertEqual([o.kind.name for o in w.ahead()], ["crate2"])


if __name__ == "__main__":
    unittest.main()
