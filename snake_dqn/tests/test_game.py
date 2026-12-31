import unittest

from game import settings as S
from game.action import Action, Direction, action_for, turn
from game.world import SnakeWorld


def world(cols=8, body=((3, 3), (2, 3), (1, 3)), direction=Direction.RIGHT, food=(6, 6)):
    w = SnakeWorld(cols, seed=0)
    w.body = type(w.body)(body)
    w.occupied = set(body)
    w.direction = direction
    w.food = food
    w.hunger = 0
    w.alive = True
    return w


class DirectionTest(unittest.TestCase):
    def test_relative_turns(self):
        self.assertEqual(turn(Direction.UP, Action.LEFT), Direction.LEFT)
        self.assertEqual(turn(Direction.UP, Action.RIGHT), Direction.RIGHT)
        self.assertEqual(turn(Direction.LEFT, Action.STRAIGHT), Direction.LEFT)
        self.assertEqual(turn(Direction.LEFT, Action.LEFT), Direction.DOWN)

    def test_action_for_and_u_turns(self):
        for cur in Direction:
            for act in Action:
                self.assertEqual(action_for(cur, turn(cur, act)), act)
            self.assertIsNone(action_for(cur, Direction((int(cur) + 2) % 4)))


class WorldTest(unittest.TestCase):
    def test_reset_makes_a_valid_start(self):
        for seed in range(60):
            w = SnakeWorld(S.MIN_GRID, seed=seed)
            self.assertEqual(len(w.body), S.START_LENGTH)
            self.assertEqual(len(w.occupied), S.START_LENGTH)
            self.assertNotIn(w.food, w.occupied)
            self.assertFalse(w.is_blocked((w.head[0] + w.direction.vector[0],
                                           w.head[1] + w.direction.vector[1])))

    def test_same_seed_same_game(self):
        a, b = SnakeWorld(10, seed=5), SnakeWorld(10, seed=5)
        self.assertEqual((list(a.body), a.food), (list(b.body), b.food))
        a.reset(9)
        b.reset(9)
        self.assertEqual((list(a.body), a.food), (list(b.body), b.food))

    def test_moving_keeps_length_and_follows_the_head(self):
        w = world()
        r = w.advance(Action.STRAIGHT)
        self.assertEqual((r.ate, r.died), (False, False))
        self.assertEqual(list(w.body), [(4, 3), (3, 3), (2, 3)])

    def test_turning(self):
        w = world()                          # heading right: left turn goes up (y - 1)
        w.advance(Action.LEFT)
        self.assertEqual(w.head, (3, 2))
        self.assertEqual(w.direction, Direction.UP)

    def test_eating_grows_scores_and_moves_the_food(self):
        w = world(food=(4, 3))
        r = w.advance(Action.STRAIGHT)
        self.assertTrue(r.ate)
        self.assertEqual((w.score, w.length, w.hunger), (1, 4, 0))
        self.assertNotEqual(w.food, (4, 3))
        self.assertNotIn(w.food, w.occupied)

    def test_walls_kill(self):
        w = world(body=((7, 3), (6, 3), (5, 3)))
        r = w.advance(Action.STRAIGHT)
        self.assertEqual((r.died, r.reason, w.alive), (True, "wall", False))

    def test_own_body_kills(self):
        body = ((3, 3), (3, 4), (2, 4), (2, 3), (2, 2))      # heading up would be fine; turn into it
        w = world(body=body, direction=Direction.UP, food=(7, 7))
        r = w.advance(Action.LEFT)                           # (2, 3) is body
        self.assertEqual((r.died, r.reason), (True, "body"))

    def test_the_tail_cell_is_free_to_enter(self):
        body = ((3, 3), (4, 3), (4, 2), (3, 2))              # square; tail (3,2) is above head
        w = world(body=body, direction=Direction.RIGHT, food=(7, 7))
        self.assertFalse(w.is_blocked((3, 2)))
        r = w.advance(Action.LEFT)                           # right -> left turn = up
        self.assertFalse(r.died)

    def test_a_dead_world_stays_dead(self):
        w = world(body=((7, 3), (6, 3), (5, 3)))
        w.advance(Action.STRAIGHT)
        before = (list(w.body), w.steps)
        r = w.advance(Action.STRAIGHT)
        self.assertTrue(r.died)
        self.assertEqual((list(w.body), w.steps), before)

    def test_starvation_ends_endless_loops(self):
        w = world(food=(7, 7))
        w.starve_factor = 1.0                                # limit = 64 moves without eating
        w.hunger = w.starve_limit - 1
        self.assertFalse(w.advance(Action.STRAIGHT).died)    # still at the limit: alive
        r = w.advance(Action.STRAIGHT)                       # one move over it
        self.assertEqual((r.died, r.reason), (True, "starved"))

    def test_search_counts_cells_and_finds_the_food_and_tail(self):
        w = world()                                  # head (3,3) heading right, food (6,6)
        area, food_distance, tail = w.search((4, 3))
        self.assertEqual(area, 8 * 8)                # body cells free up as the snake moves on
        self.assertEqual(food_distance, 6)           # 1 move to (4,3) + 2 + 3 more
        self.assertTrue(tail)
        self.assertEqual(w.search((2, 3)), (0, None, False))      # blocked cell
        self.assertEqual(w.flood((4, 3)), (64, True))

    def test_search_knows_a_body_wall_is_not_passable_yet_but_the_tail_end_is(self):
        column = tuple((3, 7 - i) for i in range(8))          # a wall across the whole board
        w = world(body=column, direction=Direction.UP, food=(5, 3))
        w.body = type(w.body)(column)
        # (3,0) is the tail, free after 1 move, so the food on the other side is reachable, but
        # only by the short cut through the part of the wall that has already moved on
        area, food_distance, tail = w.search((2, 3))
        self.assertEqual(food_distance, 6)
        self.assertTrue(tail)

    def test_filling_the_board_wins(self):
        w = SnakeWorld(5, seed=0)
        cells = [(x, y) if y % 2 == 0 else (4 - x, y) for y in range(5) for x in range(5)]
        body = cells[:24][::-1]                       # snake covers everything but the last cell
        w.body = type(w.body)(body)
        w.occupied = set(body)
        last = cells[24]
        w.food = last
        (hx, hy), (px, py) = body[0], body[1]
        w.direction = Direction({(0, -1): 0, (1, 0): 1, (0, 1): 2, (-1, 0): 3}[(hx - px, hy - py)])
        r = w.advance(Action.STRAIGHT if (hx + w.direction.vector[0],
                                          hy + w.direction.vector[1]) == last else
                      (Action.LEFT if turn(w.direction, Action.LEFT).vector ==
                       (last[0] - hx, last[1] - hy) else Action.RIGHT))
        self.assertEqual((r.ate, r.won, r.died), (True, True, False))
        self.assertTrue(w.won and not w.alive)

    def test_small_boards_are_rejected(self):
        with self.assertRaises(ValueError):
            SnakeWorld(4)


if __name__ == "__main__":
    unittest.main()
