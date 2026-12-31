"""Rules of Tetris (no TensorFlow, no pygame)."""
import random
import unittest

import numpy as np

from game import settings as S
from game.action import Action
from game.pieces import KINDS, SHAPES, rotation_count, shape_of
from game.tetris import Tetris, bumpiness, column_heights, count_holes


def game_with(rows, current="O", nxt="T", seed=1) -> Tetris:
    """A game whose board is given as a list of strings ('#' = filled), bottom rows last."""
    g = Tetris(seed)
    grid = np.zeros((S.ROWS, S.COLS), np.uint8)
    for i, text in enumerate(reversed(rows)):
        for j, ch in enumerate(text):
            if ch == "#":
                grid[S.ROWS - 1 - i, j] = 1
    g.grid, g.current, g.next = grid, current, nxt
    return g


class PieceTest(unittest.TestCase):
    def test_rotation_counts_and_cells(self):
        self.assertEqual({k: rotation_count(k) for k in KINDS},
                         {"I": 2, "O": 1, "T": 4, "S": 2, "Z": 2, "J": 4, "L": 4})
        for kind in KINDS:
            for shape in SHAPES[kind]:
                self.assertEqual(len(shape.cells), 4)
                self.assertEqual(min(r for r, _ in shape.cells), 0)
                self.assertEqual(min(c for _, c in shape.cells), 0)
        self.assertEqual((shape_of("I", 0).width, shape_of("I", 1).height), (4, 4))

    def test_action_encoding(self):
        self.assertEqual(Action.count(), 40)
        self.assertEqual(Action.decode(Action.encode(3, 7)), (3, 7))


class BagTest(unittest.TestCase):
    def test_seven_bag_deals_every_piece_once_per_bag(self):
        g = Tetris(5)
        seen = [g.current, g.next] + [g._draw() for _ in range(12)]
        for start in (0, 7):
            self.assertEqual(sorted(seen[start:start + 7]), sorted(KINDS))

    def test_same_seed_same_pieces(self):
        a, b = Tetris(3), Tetris(3)
        self.assertEqual([a._draw() for _ in range(30)], [b._draw() for _ in range(30)])


class PlacementTest(unittest.TestCase):
    def test_o_piece_drops_to_the_floor(self):
        g = game_with([], "O")
        result = g.place(Action.encode(0, 4))
        self.assertTrue(result.placed)
        self.assertEqual(int((g.grid[S.ROWS - 2:, 4:6] > 0).sum()), 4)
        self.assertEqual(g.pieces, 1)

    def test_piece_rests_on_the_stack(self):
        g = game_with(["#.........", "#........."], "O")
        g.place(Action.encode(0, 0))
        self.assertEqual(int((g.grid[:, 0] > 0).sum()), 4)         # two old cells + 2 new ones in column 0
        self.assertEqual(int(column_heights(g.grid)[0]), 4)

    def test_overhang_creates_a_hole(self):
        g = game_with(["..#......."], "O")
        g.place(Action.encode(0, 1))
        self.assertGreaterEqual(count_holes(g.grid), 1)

    def test_illegal_placements_do_nothing(self):
        g = game_with([], "O")
        before = g.grid.copy()
        for action in (Action.encode(0, 9), Action.encode(1, 0), Action.encode(3, 3)):
            result = g.place(action)
            self.assertFalse(result.placed)
        self.assertTrue(np.array_equal(g.grid, before))
        self.assertEqual(g.pieces, 0)

    def test_legal_actions_match_place(self):
        g = Tetris(2)
        for _ in range(25):
            legal = set(g.legal_actions())
            for a in range(S.ACTIONS):
                probe = g.copy()
                self.assertEqual(probe.place(a).placed, a in legal, a)
            if not legal:
                break
            g.place(random.Random(g.pieces).choice(sorted(legal)))

    def test_single_line_clear_and_score(self):
        g = game_with(["#########."], "I")
        g.grid[S.ROWS - 2, 0] = 1                                  # something above that must fall
        result = g.place(Action.encode(1, 9))                       # vertical I into the last column
        self.assertEqual(result.lines, 1)
        self.assertEqual((g.lines, g.score), (1, 100))
        self.assertEqual(int(g.grid[S.ROWS - 1, 0]), 1)             # the cell above the line fell down

    def test_tetris_scores_800_at_level_zero(self):
        rows = ["#########."] * 4
        g = game_with(rows, "I")
        result = g.place(Action.encode(1, 9))
        self.assertEqual((result.lines, g.score), (4, 800))
        self.assertEqual(int(g.grid.sum()), 0)

    def test_level_rises_every_ten_lines(self):
        g = Tetris(1)
        g.lines = 9
        g.grid[S.ROWS - 1, :9] = 1
        g.current = "I"
        g.place(Action.encode(1, 9))
        self.assertEqual((g.lines, g.level), (10, 1))

    def test_game_over_when_the_stack_reaches_the_top(self):
        g = Tetris(1)
        g.grid[1:, :] = 1
        g.grid[1:, 0] = 0                                           # a well so nothing clears
        g.current, g.next = "O", "O"
        # two columns of room are needed for the O; only column 0 is free below row 1
        self.assertEqual(g.legal_actions(), [])
        g.game_over = not g.legal_actions()
        self.assertTrue(g.game_over)

    def test_features(self):
        grid = np.zeros((S.ROWS, S.COLS), np.uint8)
        grid[S.ROWS - 1, 0] = 1
        grid[S.ROWS - 2, 0] = 1
        grid[S.ROWS - 1, 2] = 1
        self.assertEqual(list(column_heights(grid)[:4]), [2, 0, 1, 0])
        grid[S.ROWS - 3, 2] = 1                                     # cap over the filled cell: no hole
        grid[S.ROWS - 2, 4] = 1                                     # a floating cell leaves a hole
        self.assertEqual(count_holes(grid), 1 + 1)
        self.assertEqual(bumpiness(grid), int(np.abs(np.diff(column_heights(grid))).sum()))

    def test_copy_is_independent(self):
        g = Tetris(4)
        c = g.copy()
        c.place(c.legal_actions()[0])
        self.assertEqual(g.pieces, 0)
        self.assertEqual(int(g.grid.sum()), 0)

    def test_same_seed_same_game(self):
        def play(seed):
            g, rng = Tetris(seed), random.Random(0)
            while not g.game_over and g.pieces < 200:
                g.place(rng.choice(g.legal_actions()))
            return g.grid.tobytes(), g.lines, g.pieces
        self.assertEqual(play(7), play(7))


class FallingPieceTest(unittest.TestCase):
    def test_fits_and_lock_at(self):
        g = game_with([], "O")
        shape = shape_of("O", 0)
        y, x = g.spawn_position()
        self.assertTrue(g.fits(shape, y, x))
        self.assertFalse(g.fits(shape, S.ROWS - 1, x))              # would stick out of the bottom
        self.assertFalse(g.fits(shape, y, -1))
        g.lock_at(shape, S.ROWS - 2, x)
        self.assertEqual(int(g.grid.sum()) > 0, True)
        self.assertEqual(g.pieces, 1)


if __name__ == "__main__":
    unittest.main()
