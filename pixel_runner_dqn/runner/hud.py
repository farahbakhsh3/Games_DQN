from dataclasses import dataclass
from typing import Optional


@dataclass
class Hud:
    """Everything the renderer draws on top of the world."""

    score: int = 0
    high_score: Optional[int] = None    # None = don't show it
    show_score: bool = True             # False while the score is blinking
    title: str = ""                     # big centred text (e.g. GAME OVER)
    subtitle: str = ""                  # small centred text
    info: str = ""                      # small grey text, top-left
    night: bool = False                 # inverted colours
