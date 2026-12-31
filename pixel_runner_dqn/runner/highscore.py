from pathlib import Path
from typing import Optional, Union


class HighScoreStore:
    """Remembers the best score between runs in a tiny text file."""

    DEFAULT_PATH = Path(__file__).resolve().parent.parent / "runner_highscore.txt"

    def __init__(self, path: Optional[Union[str, Path]] = None):
        self.path = Path(path) if path else self.DEFAULT_PATH

    def load(self) -> int:
        try:
            return int(self.path.read_text().strip())
        except (OSError, ValueError):
            return 0

    def save(self, value: int) -> None:
        try:
            self.path.write_text(str(int(value)))
        except OSError:
            pass
