import csv
import os
from typing import List, Sequence


class CsvLog:
    """Append-only CSV file; writes the header only when the file is new."""

    def __init__(self, path: str, header: Sequence[str]):
        is_new = not os.path.exists(path) or os.path.getsize(path) == 0
        self._file = open(path, "a", newline="")
        self._writer = csv.writer(self._file)
        if is_new:
            self._writer.writerow(header)
            self._file.flush()

    def write(self, row: Sequence) -> None:
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    @staticmethod
    def read(path: str) -> List[dict]:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
