"""Rules of 2048 (no TensorFlow, no pygame)."""
import unittest

from game import settings as S
from game.action import Action
from game.board import Board, slide_row


def board_with(rows, seed=1) -> Board:
    b = Board(seed)
    b.rows = tuple(tuple(r) for r in rows)
    b.max_exp = max(max(r) for r in rows)
    return b


class SlideRowTest(unittest.TestCase):
    def test_basic_slides_and_merges(self):
        self.assertEqual(slide_row((0, 0, 0, 0))[0], (0, 0, 0, 0))
        self.assertEqual(slide_row((0, 1, 0, 1))[0], (2, 0, 0, 0))
        self.assertEqual(slide_row((1, 1, 1, 1))[0], (2, 2, 0, 0))     # each tile merges once
        self.assertEqual(slide_row((1, 1, 1, 0))[0], (2, 1, 0, 0))     # leftmost pair first
        self.assertEqual(slide_row((1, 2, 1, 2))[0], (1, 2, 1, 2))     # nothing to do

    def test_score_values(self):
        _, score, exps = slide_row((2, 2, 3, 3))      # 4+4 -> 8, 8+8 -> 16
        self.assertEqual((score, exps), (8 + 16, 3 + 4))


class BoardTest(unittest.TestCase):
    def test_start_has_two_tiles(self):
        b = Board(3)
        self.assertEqual(sum(v > 0 for r in b.rows for v in r), 2)
        self.assertTrue(all(v in (0, 1, 2) for r in b.rows for v in r))

    def test_each_direction(self):
        rows = [(0, 0, 0, 1), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 1)]
        for action, moved in ((Action.LEFT, True), (Action.RIGHT, False), (Action.UP, True),
                              (Action.DOWN, True)):
            b = board_with(rows)
            result = b.move(action)
            self.assertEqual(result.moved, moved, action)
        b = board_with(rows)
        self.assertEqual(b.move(Action.UP).score_gain, 4)             # the two 2s merge
        self.assertEqual(b.rows[0][3], 2)
        b = board_with([(0, 0, 0, 1), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)])
        b.move(Action.LEFT)
        self.assertEqual(b.rows[0][0], 1)
        b = board_with([(1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)])
        b.move(Action.DOWN)
        self.assertEqual(b.rows[3][0], 1)

    def test_illegal_move_changes_nothing_and_spawns_nothing(self):
        b = board_with([(1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)])
        before = b.rows
        result = b.move(Action.LEFT)
        self.assertFalse(result.moved)
        self.assertEqual((b.rows, b.moves, b.score), (before, 0, 0))

    def test_spawn_probability(self):
        fours = 0
        for seed in range(2000):
            b = Board(seed)
            fours += sum(v == 2 for r in b.rows for v in r)
        self.assertTrue(0.07 < fours / (2000 * 2) < 0.13)

    def test_game_over_and_legal_moves(self):
        full = [(1, 2, 1, 2), (2, 1, 2, 1), (1, 2, 1, 2), (2, 1, 2, 1)]
        b = board_with(full)
        self.assertEqual(b.legal_moves(), (False,) * 4)
        self.assertTrue(b.game_over)
        full[0] = (1, 1, 1, 2)
        self.assertFalse(board_with(full).game_over)
        legal = board_with(full).legal_moves()
        self.assertTrue(legal[Action.LEFT] and legal[Action.RIGHT])

    def test_last_move_can_end_the_game(self):
        b = board_with([(1, 2, 1, 2), (2, 1, 2, 1), (1, 2, 1, 2), (2, 1, 3, 3)])
        result = b.move(Action.LEFT)       # merges 3+3 -> 4, then a tile spawns into the gap
        self.assertTrue(result.moved)
        self.assertEqual(result.score_gain, 16)

    def test_max_tile_and_score_tracking(self):
        b = board_with([(9, 9, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)])
        b.move(Action.LEFT)
        self.assertEqual((b.max_exp, b.max_tile, b.score), (10, 1024, 1024))

    def test_same_seed_same_game(self):
        def play(seed):
            b = Board(seed)
            for i in range(100):
                for a in (Action.LEFT, Action.DOWN, Action.RIGHT, Action.UP):
                    if b.move(a).moved:
                        break
            return b.rows, b.score
        self.assertEqual(play(5), play(5))
        self.assertNotEqual(play(5), play(6))

    def test_copy_is_independent(self):
        b = Board(2)
        c = b.copy()
        c.move(Action.LEFT)
        c.move(Action.DOWN)
        self.assertNotEqual((b.rows, b.moves), (c.rows, c.moves))

    def test_board_never_loses_tiles_value(self):
        b = Board(4)
        for i in range(200):
            before = sum(1 << v for r in b.rows for v in r if v)
            for a in (Action.LEFT, Action.DOWN, Action.RIGHT, Action.UP):
                result = b.move(a)
                if result.moved:
                    break
            else:
                break
            after = sum(1 << v for r in b.rows for v in r if v)
            self.assertIn(after - before, (2, 4))        # only the spawned tile adds value


if __name__ == "__main__":
    unittest.main()
