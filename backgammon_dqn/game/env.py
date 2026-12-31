"""Reinforcement-learning environment for backgammon.

One agent decision = one checker move (a source point and a die). When the agent has used its
dice (or cannot move any more), the opponent plays a full turn by itself, then the agent rolls.
The reward comes only at the end of a game.
"""
import random
from typing import List, Optional, Tuple

import numpy as np

from game import settings as S
from game.action import Action
from game.backgammon import Position, _remove, legal_moves, roll_to_dice, turn_outcomes
from game.env_config import EnvConfig
from game.policies import choose_turn

# observation layout
MY_POINTS = 0                     # 0..23   my checkers / 15
OPP_POINTS = 24                   # 24..47  opponent checkers / 15 (in my point numbering)
MY_BAR, OPP_BAR, MY_OFF, OPP_OFF = 48, 49, 50, 51
DICE = 52                         # 4 slots x 7 one-hot (0 = empty slot, 1..6 = die face)
LEGAL = slice(80, 80 + S.ACTIONS) # 150 legal-move flags (action index)
PIPS = 230                        # my pips / 167, opponent pips / 167
OBS_SIZE = 232


def observe_position(p: Position, rem, legal) -> np.ndarray:
    o = np.zeros(OBS_SIZE, np.float32)
    n = float(S.CHECKERS)
    for i, c in enumerate(p.board):
        if c > 0:
            o[MY_POINTS + i] = c / n
        elif c < 0:
            o[OPP_POINTS + i] = -c / n
    o[MY_BAR], o[OPP_BAR] = p.bar / n, p.opp_bar / n
    o[MY_OFF], o[OPP_OFF] = p.off / n, p.opp_off / n
    dice = sorted(rem, reverse=True)
    for k in range(S.DICE_SLOTS):
        v = dice[k] if k < len(dice) else 0
        o[DICE + 7 * k + v] = 1.0
    for src, die, _q in legal:
        o[80 + Action.encode(src, die)] = 1.0
    o[PIPS] = min(1.0, p.pips() / S.PIP_TOTAL)
    o[PIPS + 1] = min(1.0, p.opp_pips() / S.PIP_TOTAL)
    return o


def position_from_obs(o) -> Tuple[Position, Tuple[int, ...]]:
    """Rebuilds the position and the remaining dice from an observation."""
    n = float(S.CHECKERS)
    board = []
    for i in range(S.POINTS):
        board.append(int(round(o[MY_POINTS + i] * n)) - int(round(o[OPP_POINTS + i] * n)))
    rem = []
    for k in range(S.DICE_SLOTS):
        for v in range(1, S.DIE_FACES + 1):
            if o[DICE + 7 * k + v] > 0.5:
                rem.append(v)
    p = Position(board, int(round(o[MY_BAR] * n)), int(round(o[OPP_BAR] * n)),
                 int(round(o[MY_OFF] * n)), int(round(o[OPP_OFF] * n)))
    return p, tuple(sorted(rem, reverse=True))


class BackgammonEnv:
    n_actions = S.ACTIONS
    OBS_SIZE = OBS_SIZE

    def __init__(self, config: Optional[EnvConfig] = None, max_steps: int = 0, seed: Optional[int] = None):
        self.config = config or EnvConfig()
        self.max_steps = int(max_steps)           # 0 = never truncate (in agent decisions)
        self.rng = random.Random(seed)
        self.steps = 0
        self.reset_state()

    def reset_state(self) -> None:
        self.pos = Position.start()
        self.rem: Tuple[int, ...] = ()
        self.done = False
        self.turns = 0
        self.won: Optional[bool] = None
        self.gammon = False
        self._cache = None

    # ------------------------------------------------------------- public
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = random.Random(seed)
        self.steps = 0
        self.reset_state()
        a, b = self._die(), self._die()
        while a == b:                             # the opening roll: ties are re-rolled
            a, b = self._die(), self._die()
        if a > b:
            self.rem = tuple(sorted((a, b), reverse=True))
        else:
            self._opp_turn((a, b))                # the opponent's opening move (both dice)
            self._start_agent_turn()
        return self.observe()

    def legal_actions(self) -> List[int]:
        return [Action.encode(s, d) for s, d, _ in self._legal()]

    def step(self, action: int):
        if self.done:
            raise RuntimeError("the game is over; call reset()")
        src, die = Action.decode(action)
        match = [q for s, d, q in self._legal() if s == src and d == die]
        if not match:
            raise ValueError(f"illegal action: source {src}, die {die}")
        self.pos = match[0]
        self.rem = _remove(self.rem, die)
        self._cache = None
        self.steps += 1
        reward = 0.0
        if self.pos.won():
            reward = self._finish(True)
        elif not self.rem or not self._legal():
            reward = self._end_turn()
        truncated = (not self.done) and self.max_steps > 0 and self.steps >= self.max_steps
        info = {"won": self.won is True, "gammon": int(self.won is True and self.gammon),
                "gammoned": int(self.won is False and self.gammon), "off": self.pos.off,
                "opp_off": self.pos.opp_off, "turns": self.turns,
                "score": int(self.won is True), "borne_off": self.pos.off}
        return self.observe(), float(reward), bool(self.done), bool(truncated), info

    def observe(self) -> np.ndarray:
        if self.done:
            return np.zeros(OBS_SIZE, np.float32)
        return observe_position(self.pos, self.rem, self._legal())

    # ------------------------------------------------------------ internals
    def _die(self) -> int:
        return self.rng.randint(1, 6)

    def _legal(self):
        if self._cache is None:
            key = (self.pos.key(), self.rem)
            self._cache = legal_moves(self.pos, self.rem) if self.rem else []
            self._cache_key = key
        return self._cache

    def _end_turn(self) -> float:
        self.turns += 1
        reward = self._opp_turn()
        if not self.done:
            reward += self._start_agent_turn()
        return reward

    def _start_agent_turn(self) -> float:
        reward = 0.0
        while True:
            self.rem = tuple(sorted(roll_to_dice(self._die(), self._die()), reverse=True))
            self._cache = None
            if self._legal():
                return reward
            self.turns += 1                       # no legal move: the turn is lost
            reward += self._opp_turn()
            if self.done:
                return reward

    def _opp_turn(self, dice=None) -> float:
        if dice is None:
            dice = roll_to_dice(self._die(), self._die())
        opp = self.pos.flip()
        choice = choose_turn(turn_outcomes(opp, dice), self.config.opponent, self.rng)
        self.pos = choice.flip()
        self._cache = None
        if self.pos.opp_off == S.CHECKERS:
            return self._finish(False)
        return 0.0

    def _finish(self, agent_won: bool) -> float:
        self.done = True
        self.won = agent_won
        r = self.config.rewards
        self._cache = None
        if agent_won:
            self.gammon = self.pos.opp_off == 0
            return r.win_reward + (r.gammon_bonus if self.gammon else 0.0)
        self.gammon = self.pos.off == 0
        return -r.loss_penalty - (r.gammon_penalty if self.gammon else 0.0)
