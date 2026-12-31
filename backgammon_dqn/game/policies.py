"""Opponents and the heuristic used by them (they choose among complete turns)."""
import random
from typing import List, Sequence

import numpy as np

from game import settings as S
from game.backgammon import Position


def heuristic_score(p: Position) -> float:
    """Judges a position for the player to move: race, blots, made points, checkers borne off."""
    blots = sum(1 for c in p.board if c == 1)
    made = sum(1 for c in p.board if c >= 2)
    return ((p.opp_pips() - p.pips()) / 25.0 - 0.8 * blots + 0.4 * made
            + 0.5 * (p.off - p.opp_off) / S.CHECKERS - 2.0 * p.bar)


def choose_turn(outcomes: Sequence[Position], policy: str, rng: random.Random) -> Position:
    if policy == "random":
        return outcomes[rng.randrange(len(outcomes))]
    if policy == "heuristic":
        scores = [heuristic_score(p) for p in outcomes]
        best = max(scores)
        options = [p for p, s in zip(outcomes, scores) if s >= best - 1e-9]
        return options[rng.randrange(len(options))]
    raise ValueError(f"unknown policy {policy}")
