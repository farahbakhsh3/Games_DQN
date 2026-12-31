import random
import unittest

from game import settings as S
from game.backgammon import Position, can_move, legal_moves, roll_to_dice, turn_outcomes


def empty(**kw):
    return Position([0] * 24, **kw)


def with_points(points: dict, **kw):
    b = [0] * 24
    for i, c in points.items():
        b[i] = c
    return Position(b, **kw)


class StartTest(unittest.TestCase):
    def test_start_position_and_pips(self):
        p = Position.start()
        self.assertEqual(sum(c for c in p.board if c > 0), 15)
        self.assertEqual(sum(-c for c in p.board if c < 0), 15)
        self.assertEqual(p.pips(), 167)
        self.assertEqual(p.opp_pips(), 167)

    def test_flip_is_an_involution_and_swaps_pips(self):
        p = Position.start()
        self.assertEqual(p.flip().flip(), p)
        self.assertEqual(p.flip().pips(), p.opp_pips())

    def test_opening_moves_for_6_1_are_the_known_set(self):
        p = Position.start()
        outs = turn_outcomes(p, (6, 1))
        self.assertEqual(len(outs), len(set(outs)))
        for o in outs:
            self.assertEqual(o.pips(), 167 - 7)  # both dice used
        # 13/7 8/7 (a point on the bar-side 7 with two checkers) is among them
        made7 = [o for o in outs if o.board[6] == 2]
        self.assertTrue(made7)


class MoveTest(unittest.TestCase):
    def test_simple_move(self):
        p = with_points({5: 2, 0: -2})
        q = can_move(p, 5, 3)
        self.assertEqual(q.board[2], 1)
        self.assertEqual(q.board[5], 1)

    def test_hit_sends_the_blot_to_the_opponent_bar(self):
        p = with_points({5: 2, 2: -1})
        q = can_move(p, 5, 3)
        self.assertEqual(q.board[2], 1)
        self.assertEqual(q.opp_bar, 1)

    def test_blocked_point_cannot_be_landed_on(self):
        p = with_points({5: 2, 2: -2})
        self.assertIsNone(can_move(p, 5, 3))

    def test_must_enter_from_bar_first(self):
        p = with_points({5: 2}, bar=1)
        self.assertIsNone(can_move(p, 5, 3))
        q = can_move(p, S.BAR, 3)                # enters on point index 21
        self.assertEqual(q.board[21], 1)
        self.assertEqual(q.bar, 0)

    def test_entering_on_a_blocked_point_is_illegal(self):
        p = with_points({5: 2, 21: -2}, bar=1)
        self.assertIsNone(can_move(p, S.BAR, 3))

    def test_bear_off_needs_all_home(self):
        p = with_points({5: 1, 10: 1})
        self.assertIsNone(can_move(p, 5, 6))
        home = with_points({5: 1, 2: 1})
        self.assertIsNotNone(can_move(home, 5, 6))

    def test_overshoot_only_from_the_highest_point(self):
        p = with_points({4: 1, 2: 1})            # all home; index 4 is the highest occupied point
        self.assertIsNone(can_move(p, 2, 6))     # a 6 from index 2 overshoots while index 4 is occupied
        self.assertIsNotNone(can_move(p, 4, 6))
        self.assertIsNotNone(can_move(p, 4, 5))  # exact bear-off is always fine
        self.assertIsNotNone(can_move(with_points({2: 1, 1: 1}), 2, 6))  # highest point, overshoot ok

    def test_bear_off_counts(self):
        p = with_points({0: 15}, off=0)
        q = can_move(p, 0, 1)
        self.assertEqual(q.off, 1)
        self.assertEqual(q.board[0], 14)


class RulesTest(unittest.TestCase):
    def test_must_use_both_dice_when_possible(self):
        p = with_points({10: 1, 0: 1, 1: 1})     # a 2 and a 3 can both be played from 10
        outs = turn_outcomes(p, (3, 2))
        self.assertTrue(all(o.pips() == p.pips() - 5 for o in outs))

    def test_higher_die_when_only_one_can_be_played(self):
        # with 5-3 only the 5 can be played (the 3 is blocked after it), so the 5 is forced
        p = with_points({3: 1, 2: -2, 1: -2, 0: -2, 6: -2})
        moves = legal_moves(p, (5, 3))
        dice = {d for _, d, _ in moves}
        self.assertEqual(dice, {5})              # must play the higher die

    def test_double_gives_four_moves(self):
        p = Position.start()
        self.assertEqual(roll_to_dice(3, 3), (3, 3, 3, 3))
        outs = turn_outcomes(p, (3, 3, 3, 3))
        self.assertTrue(all(o.pips() == 167 - 12 for o in outs))

    def test_no_legal_move_means_the_turn_passes(self):
        p = with_points({0: 1, 1: -2, 2: -2, 3: -2, 4: -2, 5: -2, 6: -2, 18: -2}, bar=1)
        outs = turn_outcomes(p, (6, 6))          # entering with a 6 is blocked on point 19
        self.assertEqual(outs, [p])

    def test_all_outcomes_are_legal_and_distinct(self):
        rng = random.Random(3)
        p = Position.start()
        for _ in range(200):
            dice = roll_to_dice(rng.randint(1, 6), rng.randint(1, 6))
            outs = turn_outcomes(p, dice)
            self.assertEqual(len(outs), len(set(outs)))
            for o in outs:
                self.assertEqual(sum(c for c in o.board if c > 0) + o.off + o.bar, 15)
                self.assertEqual(sum(-c for c in o.board if c < 0) + o.opp_off + o.opp_bar, 15)
            p = outs[rng.randrange(len(outs))].flip()   # the opponent's turn, then mine
            if p.won() or p.opp_won():
                p = Position.start()

    def test_random_games_end_with_a_winner(self):
        rng = random.Random(9)
        for g in range(5):
            p = Position.start()
            for turn in range(2000):
                dice = roll_to_dice(rng.randint(1, 6), rng.randint(1, 6))
                outs = turn_outcomes(p, dice)
                p = outs[rng.randrange(len(outs))]
                if p.won() or p.opp_won():
                    break
                p = p.flip()
            self.assertTrue(p.won() or p.opp_won())


if __name__ == "__main__":
    unittest.main()
