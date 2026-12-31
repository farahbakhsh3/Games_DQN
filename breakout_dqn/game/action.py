class Action:
    """0 = stay, 1 = move left, 2 = move right."""
    STAY, LEFT, RIGHT = 0, 1, 2
    NAMES = ("stay", "left", "right")

    @staticmethod
    def count() -> int:
        return 3

    @staticmethod
    def direction(action: int) -> int:
        """-1, 0 or +1 for the paddle."""
        return (0, -1, 1)[int(action)]
