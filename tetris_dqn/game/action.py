from typing import Tuple

from game import settings as S


class Action:
    """An action drops the current piece in rotation r (0-3) with its left edge at column x
    (0-9): action = r * 10 + x. Moves that do not fit are illegal (masked)."""

    @staticmethod
    def count() -> int:
        return S.ACTIONS

    @staticmethod
    def encode(rotation: int, column: int) -> int:
        return rotation * S.COLS + column

    @staticmethod
    def decode(action: int) -> Tuple[int, int]:
        return int(action) // S.COLS, int(action) % S.COLS
