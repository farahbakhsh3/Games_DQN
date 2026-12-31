"""Backgammon rules (pure Python, no randomness here).

A ``Position`` is always written from the point of view of the player to move ("me"):
* ``board[i] > 0``  : my checkers on point index i (I move from 23 towards 0; my home is 0..5)
* ``board[i] < 0``  : the opponent's checkers on point index i (-board[i] of them)
* ``bar`` / ``off`` : my checkers on the bar / borne off, ``opp_bar`` / ``opp_off`` the opponent's.

``flip()`` turns a position around, so the opponent's turn is computed exactly like mine.
"""
from typing import Dict, FrozenSet, Iterator, List, Optional, Sequence, Tuple

from game import settings as S


class Position:
    __slots__ = ("board", "bar", "opp_bar", "off", "opp_off")

    def __init__(self, board: Sequence[int], bar: int = 0, opp_bar: int = 0, off: int = 0, opp_off: int = 0):
        self.board = tuple(int(v) for v in board)
        self.bar, self.opp_bar, self.off, self.opp_off = int(bar), int(opp_bar), int(off), int(opp_off)

    @staticmethod
    def start() -> "Position":
        b = [0] * S.POINTS
        b[23], b[12], b[7], b[5] = 2, 5, 3, 5          # my checkers
        b[0], b[11], b[16], b[18] = -2, -5, -3, -5     # the opponent's checkers
        return Position(b)

    def key(self):
        return (self.board, self.bar, self.opp_bar, self.off, self.opp_off)

    def __eq__(self, other):
        return isinstance(other, Position) and self.key() == other.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        return f"Position({self.board}, bar={self.bar}, opp_bar={self.opp_bar}, off={self.off}, opp_off={self.opp_off})"

    def flip(self) -> "Position":
        return Position(tuple(-self.board[S.POINTS - 1 - i] for i in range(S.POINTS)),
                        self.opp_bar, self.bar, self.opp_off, self.off)

    def pips(self) -> int:
        """My pip count (distance to bearing off; a checker on the bar counts 25)."""
        total = self.bar * (S.BAR + 1)
        for i, c in enumerate(self.board):
            if c > 0:
                total += c * (i + 1)
        return total

    def opp_pips(self) -> int:
        total = self.opp_bar * (S.BAR + 1)
        for i, c in enumerate(self.board):
            if c < 0:
                total += -c * (S.POINTS - i)
        return total

    def won(self) -> bool:
        return self.off == S.CHECKERS

    def opp_won(self) -> bool:
        return self.opp_off == S.CHECKERS

    def all_home(self) -> bool:
        return self.bar == 0 and all(c <= 0 for c in self.board[6:])


def can_move(p: Position, src: int, die: int) -> Optional[Position]:
    """The position after moving one checker from ``src`` by ``die``, or None if illegal."""
    b = list(p.board)
    bar, opp_bar, off = p.bar, p.opp_bar, p.off
    if src == S.BAR:
        if p.bar == 0:
            return None
        dst = S.POINTS - die                           # entering: die 1 -> point 24, die 6 -> point 19
        if b[dst] < -1:
            return None
        bar -= 1
    else:
        if p.bar > 0 or src < 0 or src >= S.POINTS or b[src] <= 0:
            return None
        dst = src - die
        if dst >= 0:
            if b[dst] < -1:
                return None
        else:
            # bearing off: every checker must be home; an overshoot only from the highest point
            if not p.all_home():
                return None
            if dst != -1 and any(b[j] > 0 for j in range(src + 1, 6)):
                return None
        b[src] -= 1
    if dst < 0:
        off += 1
    else:
        if b[dst] == -1:                               # hit the opponent's blot
            b[dst] = 0
            opp_bar += 1
        b[dst] += 1
    return Position(b, bar, opp_bar, off, p.opp_off)


def _remove(rem: Tuple[int, ...], die: int) -> Tuple[int, ...]:
    lst = list(rem)
    lst.remove(die)
    return tuple(lst)


def _raw_moves(p: Position, rem: Tuple[int, ...]) -> Iterator[Tuple[int, int, Position]]:
    """Every single legal move with one of the remaining dice: (src, die, next position)."""
    seen = set()
    for die in rem:
        if die in seen:
            continue
        seen.add(die)
        sources = [S.BAR] if p.bar else [i for i in range(S.POINTS) if p.board[i] > 0]
        for src in sources:
            q = can_move(p, src, die)
            if q is not None:
                yield src, die, q


_MEMO_LIMIT = 200_000


def _max_finals(p: Position, rem: Tuple[int, ...], memo: Dict) -> Tuple[int, FrozenSet[Position]]:
    """(longest number of moves that can be played, the positions reached with that many moves)."""
    key = (p.key(), rem)
    hit = memo.get(key)
    if hit is not None:
        return hit
    best, fins = -1, set()
    if rem:
        for _src, die, q in _raw_moves(p, rem):
            depth, sub = _max_finals(q, _remove(rem, die), memo)
            depth += 1
            if depth > best:
                best, fins = depth, set(sub)
            elif depth == best:
                fins |= sub
    res = (0, frozenset([p])) if best < 0 else (best, frozenset(fins))
    if len(memo) < _MEMO_LIMIT:
        memo[key] = res
    return res


def legal_moves(p: Position, rem: Sequence[int], memo: Optional[Dict] = None) -> List[Tuple[int, int, Position]]:
    """The legal first moves: (src, die, next position). Obeys the rules: play as many dice as
    possible; if only one die can be played, play the higher one when that is possible."""
    rem = tuple(sorted(rem, reverse=True))
    memo = {} if memo is None else memo
    scored = []
    for src, die, q in _raw_moves(p, rem):
        depth, _ = _max_finals(q, _remove(rem, die), memo)
        scored.append((depth + 1, src, die, q))
    if not scored:
        return []
    top = max(s[0] for s in scored)
    chosen = [s for s in scored if s[0] == top]
    if top == 1 and len(set(rem)) == 2:
        higher = [s for s in chosen if s[2] == rem[0]]
        if higher:
            chosen = higher
    return [(src, die, q) for _, src, die, q in chosen]


def turn_outcomes(p: Position, dice: Sequence[int]) -> List[Position]:
    """Distinct positions that a full turn with these dice can end in (``[p]`` if no move exists).
    ``dice`` is the roll: two values, or four equal values for a double."""
    rem = tuple(sorted(dice, reverse=True))
    memo: Dict = {}
    moves = legal_moves(p, rem, memo)
    if not moves:
        return [p]
    out = set()
    for _src, die, q in moves:
        out |= _max_finals(q, _remove(rem, die), memo)[1]
    return sorted(out, key=lambda x: x.key())


def roll_to_dice(a: int, b: int) -> Tuple[int, ...]:
    return (a, a, a, a) if a == b else (a, b)


def turn_finals(p: Position, rem: Sequence[int]) -> List[Position]:
    """Distinct positions reachable with the remaining dice ``rem`` by maximal legal play."""
    return sorted(_max_finals(p, tuple(sorted(rem, reverse=True)), {})[1], key=lambda x: x.key())
