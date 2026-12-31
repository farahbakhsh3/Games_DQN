"""The seven tetrominoes and all their distinct rotations."""
from typing import Dict, List, NamedTuple, Tuple

import numpy as np

# (row, col) cells of every piece in its spawn orientation
BASE = {
    "I": [(0, 0), (0, 1), (0, 2), (0, 3)],
    "O": [(0, 0), (0, 1), (1, 0), (1, 1)],
    "T": [(0, 1), (1, 0), (1, 1), (1, 2)],
    "S": [(0, 1), (0, 2), (1, 0), (1, 1)],
    "Z": [(0, 0), (0, 1), (1, 1), (1, 2)],
    "J": [(0, 0), (1, 0), (1, 1), (1, 2)],
    "L": [(0, 2), (1, 0), (1, 1), (1, 2)],
}


class Shape(NamedTuple):
    kind: str
    rotation: int
    cells: Tuple[Tuple[int, int], ...]      # normalised: min row = min col = 0
    height: int
    width: int
    bottoms: Tuple[int, ...]                # for each column: row of its lowest cell


def _normalise(cells) -> Tuple[Tuple[int, int], ...]:
    r0 = min(r for r, _ in cells)
    c0 = min(c for _, c in cells)
    return tuple(sorted((r - r0, c - c0) for r, c in cells))


def _rotate(cells) -> Tuple[Tuple[int, int], ...]:
    """90 degrees clockwise."""
    return _normalise([(c, -r) for r, c in cells])


def _build() -> Dict[str, List[Shape]]:
    out: Dict[str, List[Shape]] = {}
    for kind, cells in BASE.items():
        current, seen, shapes = _normalise(cells), set(), []
        for rotation in range(4):
            if current in seen:
                break
            seen.add(current)
            height = max(r for r, _ in current) + 1
            width = max(c for _, c in current) + 1
            bottoms = tuple(max(r for r, c in current if c == col) for col in range(width))
            shapes.append(Shape(kind, rotation, current, height, width, bottoms))
            current = _rotate(current)
        out[kind] = shapes
    return out


SHAPES: Dict[str, List[Shape]] = _build()
KINDS = "IOTSZJL"


def rotation_count(kind: str) -> int:
    return len(SHAPES[kind])


def shape_of(kind: str, rotation: int) -> Shape:
    shapes = SHAPES[kind]
    return shapes[rotation % len(shapes)]
