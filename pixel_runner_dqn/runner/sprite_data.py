"""Pixel-art data for every sprite, as plain ASCII (no pygame needed).

'#' = solid pixel, 'o' = "eye" pixel (drawn in the background colour), '.' = transparent.
Sprite sizes used by the game core are *derived* from this data, so art and
hit-boxes can never drift apart.
"""
from typing import List, Sequence, Tuple

Rows = Sequence[str]

HEAD: List[str] = [
    "......####......",
    "....########....",
    "...##########...",
    "...##oo##oo##...",
    "...##oo##oo##...",
    "...##########...",
    "....########....",
    "..############..",
    ".##############.",
    ".##.########.##.",
    ".##.########.##.",
    ".##.########.##.",
    "....########....",
    "....########....",
]
LEGS_A: List[str] = ["....###..###....", "....###..###....", "...####..####..."]
LEGS_B: List[str] = ["....###..###....", "....##....##....", "...###....###..."]
LEGS_AIR: List[str] = ["....###..###....", "....###..###....", "....###..###...."]

DUCK_A: List[str] = [
    "...........######",
    "..........########",
    "..........##oo##oo#",
    "..........#########",
    "..################",
    ".##################",
    ".##.############.##",
    "....############...",
    "...###......###...",
    "..####......####..",
]
DUCK_B: List[str] = DUCK_A[:8] + ["...###.....###....", "..####.....####..."]

DRONE_A: List[str] = [
    "..######....######..",
    "......##########....",
    "....##############..",
    "...##oo########oo##.",
    "....##############..",
    "......##########....",
    ".......##....##.....",
]
DRONE_B: List[str] = [
    "....................",
    "####################",
    "....##############..",
    "...##oo########oo##.",
    "....##############..",
    "......##########....",
    ".......##....##.....",
]

RUN_FRAMES = (HEAD + LEGS_A, HEAD + LEGS_B)
AIR_FRAME = HEAD + LEGS_AIR
DUCK_FRAMES = (DUCK_A, DUCK_B)
DRONE_FRAMES = (DRONE_A, DRONE_B)

# Crates are drawn procedurally (see SpriteFactory); only their geometry lives here.
CRATE_SIZE = 18
CRATE_GAP = 2
TALL_WIDTH = 14
TALL_HEIGHT = 32


def size_of(rows: Rows) -> Tuple[int, int]:
    """(width, height) in pixels of a sprite given as ASCII rows."""
    return max(len(r) for r in rows), len(rows)


def crate_width(count: int) -> int:
    """Width of a row of ``count`` crates."""
    return CRATE_SIZE * count + CRATE_GAP * (count - 1)
