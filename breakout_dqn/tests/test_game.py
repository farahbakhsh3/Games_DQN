import math
import unittest

from game import settings as S
from game.breakout import Breakout, predict_landing, speed_for


def launched(seed=1, lives=3) -> Breakout:
    g = Breakout(seed, lives)
    while g.serving:
        g.step(0)
    return g


class BricksTest(unittest.TestCase):
    def test_initial_wall(self):
        g = Breakout(1)
        self.assertEqual(g.remaining, S.BRICKS)
        self.assertEqual(sum(g.bricks), 96)
        self.assertEqual(S.WALL_POINTS, 384)

    def test_ball_breaks_a_brick_bounces_and_scores_row_points(self):
        g = launched()
        top_row = S.BRICK_TOP
        g.bricks = [0] * S.BRICKS
        col = 5
        g.bricks[S.BRICK_COLS * 7 + col] = 1           # bottom row: 1 point
        g.bricks[S.BRICK_COLS * 0 + 0] = 1             # keep the wall alive
        g.remaining = 2
        g.x, g.y = col * S.BRICK_W + 20, S.BRICK_BOTTOM + 12
        g.vx, g.vy = 0.0, -6.0
        total = 0
        for _ in range(10):
            total += g.step(0).points
        self.assertEqual(total, 1)
        self.assertEqual(g.score, 1)
        self.assertEqual(g.remaining, 1)
        self.assertGreater(g.vy, 0)                    # bounced back down

    def test_side_hit_flips_the_horizontal_speed(self):
        g = launched()
        g.bricks = [0] * S.BRICKS
        g.bricks[S.BRICK_COLS * 3 + 6] = 1
        g.bricks[0] = 1
        g.remaining = 2
        left = 6 * S.BRICK_W
        row_mid = S.BRICK_TOP + 3 * S.BRICK_H + 10
        g.x, g.y, g.vx, g.vy = left - 12, row_mid, 6.0, 0.5
        for _ in range(6):
            g.step(0)
        self.assertLess(g.vx, 0)
        self.assertEqual(g.remaining, 1)

    def test_upper_rows_are_worth_more(self):
        self.assertEqual(S.ROW_POINTS[0], 7)
        self.assertEqual(S.ROW_POINTS[-1], 1)
        self.assertTrue(all(a >= b for a, b in zip(S.ROW_POINTS, S.ROW_POINTS[1:])))

    def test_clearing_the_wall_builds_a_new_one(self):
        g = launched()
        g.bricks = [0] * S.BRICKS
        g.bricks[S.BRICK_COLS * 7 + 5] = 1
        g.remaining = 1
        g.x, g.y, g.vx, g.vy = 5 * S.BRICK_W + 20, S.BRICK_BOTTOM + 12, 0.0, -6.0
        cleared = False
        for _ in range(10):
            cleared |= g.step(0).wall_cleared
        self.assertTrue(cleared)
        self.assertEqual(g.walls, 1)
        self.assertEqual(g.remaining, S.BRICKS)
        self.assertTrue(g.serving)


class WallsAndPaddleTest(unittest.TestCase):
    def test_side_wall_and_ceiling_reflect(self):
        g = launched()
        g.bricks = [0] * S.BRICKS
        g.bricks[0] = 1
        g.remaining = 1
        g.x, g.y, g.vx, g.vy = 10.0, 300.0, -8.0, 0.0
        g.step(0)
        g.step(0)
        self.assertGreater(g.vx, 0)
        g.x, g.y, g.vx, g.vy = 200.0, 10.0, 0.0, -8.0
        g.step(0)
        g.step(0)
        self.assertGreater(g.vy, 0)

    def test_ceiling_touch_shrinks_the_paddle(self):
        g = launched()
        g.x, g.y, g.vx, g.vy = 200.0, 10.0, 0.0, -8.0
        g.bricks = [0] * S.BRICKS
        g.bricks[0] = 1
        g.remaining = 1
        g.step(0)
        self.assertEqual(g.paddle_w, S.PADDLE_SMALL)

    def test_paddle_angle_depends_on_where_the_ball_lands(self):
        out = {}
        for off in (-1.0, 0.0, 1.0):
            g = launched()
            g.bricks = [0] * S.BRICKS
            g.bricks[0] = 1
            g.remaining = 1
            g.paddle_x = 240.0
            g.x, g.y, g.vx, g.vy = 240.0 + off * 40.0, S.PADDLE_Y - 20, 0.0, 6.0
            hit = False
            for _ in range(10):
                hit |= g.step(0).paddle_hit
            self.assertTrue(hit)
            out[off] = (g.vx, g.vy)
        self.assertAlmostEqual(out[0.0][0], 0.0, places=6)
        self.assertLess(out[0.0][1], 0)
        self.assertLess(out[-1.0][0], 0)
        self.assertGreater(out[1.0][0], 0)
        self.assertLess(out[1.0][1], 0)
        for vx, vy in out.values():
            self.assertAlmostEqual(math.hypot(vx, vy), speed_for(1), places=6)

    def test_paddle_is_clamped_to_the_field(self):
        g = Breakout(1)
        for _ in range(100):
            g.step(-1)
        self.assertEqual(g.paddle_x, g.paddle_w / 2)
        for _ in range(200):
            g.step(1)
        self.assertEqual(g.paddle_x, S.W - g.paddle_w / 2)

    def test_missing_the_ball_costs_a_life_then_game_over(self):
        g = Breakout(2, lives=2)
        lost = 0
        for _ in range(4000):
            ev = g.step(0)
            lost += ev.life_lost
            if g.game_over:
                break
        self.assertTrue(g.game_over)
        self.assertEqual(g.lives, 0)
        self.assertEqual(lost, 2)
        self.assertFalse(g.step(1).life_lost)             # nothing happens after game over

    def test_ball_is_served_after_a_pause_with_an_upward_angle(self):
        g = Breakout(3)
        self.assertTrue(g.serving)
        for _ in range(S.SERVE_STEPS - 1):
            g.step(1)
            self.assertEqual(g.vy, 0.0)
        ev = g.step(0)
        self.assertTrue(ev.launched)
        self.assertLess(g.vy, 0)
        self.assertGreater(abs(g.vx), 0)


class PhysicsHelpersTest(unittest.TestCase):
    def test_speed_grows_and_is_capped(self):
        self.assertEqual(speed_for(0), S.SPEED_BASE)
        self.assertGreater(speed_for(S.SPEED_EVERY), speed_for(0))
        self.assertEqual(speed_for(10_000, True), S.SPEED_MAX)

    def test_landing_prediction_matches_the_simulation_without_bricks(self):
        for seed in range(6):
            g = launched(seed)
            g.bricks = [0] * S.BRICKS
            g.bricks[0] = 1
            g.remaining = 1
            g.y = 300.0
            g.vy = abs(g.vy) if seed % 2 else -abs(g.vy)
            predicted = g.landing_x
            while True:
                ev = g.step(0)
                if ev.paddle_hit or ev.life_lost:
                    break
            self.assertTrue(ev.paddle_hit or ev.life_lost)
            if ev.paddle_hit:
                self.assertAlmostEqual(g.x, predicted, delta=g.speed + 1.0)
            # (when the paddle is not underneath, the ball passes the line at about `predicted`)

    def test_copy_is_independent_and_deterministic(self):
        g = launched(4)
        c = g.copy()
        for _ in range(300):
            g.step(1)
        self.assertEqual(c.steps, S.SERVE_STEPS)
        c2 = launched(4)
        for _ in range(300):
            c.step(1)
            c2.step(1)
        self.assertEqual((c.x, c.y, c.score), (c2.x, c2.y, c2.score))
        self.assertEqual(c.bricks, c2.bricks)

    def test_same_seed_same_game(self):
        a, b = Breakout(9), Breakout(9)
        for i in range(2000):
            d = (i // 40) % 3 - 1
            a.step(d)
            b.step(d)
        self.assertEqual((a.x, a.y, a.score, a.lives), (b.x, b.y, b.score, b.lives))

    def test_reset_restores_everything(self):
        g = Breakout(1)
        for _ in range(500):
            g.step(1)
        g.reset(1)
        self.assertEqual((g.score, g.lives, g.remaining, g.walls), (0, S.LIVES, S.BRICKS, 0))


if __name__ == "__main__":
    unittest.main()
