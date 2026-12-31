import pygame

from runner.constants import DAY_BG, DAY_FG
from runner.sprite_data import CRATE_GAP, CRATE_SIZE, TALL_HEIGHT, TALL_WIDTH, Rows, crate_width


class SpriteFactory:
    """Builds pygame surfaces from the ASCII sprite data and the procedural crate drawings."""

    def __init__(self, foreground=DAY_FG, eye=DAY_BG):
        self.foreground = foreground
        self.eye = eye

    def from_rows(self, rows: Rows) -> pygame.Surface:
        width = max(len(r) for r in rows)
        surface = pygame.Surface((width, len(rows)), pygame.SRCALPHA)
        for y, row in enumerate(rows):
            for x, char in enumerate(row):
                if char == "#":
                    surface.set_at((x, y), self.foreground)
                elif char == "o":
                    surface.set_at((x, y), self.eye)
        return surface

    def crate(self, count: int) -> pygame.Surface:
        """A row of ``count`` wooden-crate shaped boxes (original design)."""
        size = CRATE_SIZE
        surface = pygame.Surface((crate_width(count), size), pygame.SRCALPHA)
        for i in range(count):
            x0 = i * (size + CRATE_GAP)
            pygame.draw.rect(surface, self.foreground, (x0, 0, size, size), 2)
            for k in range(2, size - 2):
                surface.set_at((x0 + k, k), self.foreground)
                surface.set_at((x0 + size - 1 - k, k), self.foreground)
        return surface

    def tall_crate(self) -> pygame.Surface:
        surface = pygame.Surface((TALL_WIDTH, TALL_HEIGHT), pygame.SRCALPHA)
        pygame.draw.rect(surface, self.foreground, (0, 0, TALL_WIDTH, TALL_HEIGHT), 2)
        for y in range(4, TALL_HEIGHT - 2, 6):
            pygame.draw.line(surface, self.foreground, (2, y), (TALL_WIDTH - 3, y))
        return surface
