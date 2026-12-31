from game import settings as S


class Action:
    """An action is one checker move: (source, die) -> index source * 6 + (die - 1).

    source 0..23 = a point (as seen by the player to move), 24 = the bar.
    """

    @staticmethod
    def count() -> int:
        return S.ACTIONS

    @staticmethod
    def encode(source: int, die: int) -> int:
        return source * S.DIE_FACES + (die - 1)

    @staticmethod
    def decode(action: int):
        """(source, die)."""
        return int(action) // S.DIE_FACES, int(action) % S.DIE_FACES + 1
