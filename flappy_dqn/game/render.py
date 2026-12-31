"""pygame drawing code. Every picture is made from code (no image files): an original
twilight scene with a small teal bird and stone pillars."""
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pygame

from game import settings as S
from game.pipe import Pipe
from game.world import FlappyWorld

Color = Tuple[int, int, int]

SKY_STOPS = [(0.0, (20, 26, 66)), (0.55, (84, 66, 140)), (1.0, (238, 148, 122))]
HILL_COLOR = (44, 38, 88)
PILLAR_BODY, PILLAR_LIGHT, PILLAR_DARK = (74, 88, 128), (112, 128, 172), (46, 56, 92)
PILLAR_CAP, PILLAR_OUTLINE = (94, 110, 154), (30, 38, 70)
GROUND_TOP, GROUND_DIRT, GROUND_STRIPE = (36, 112, 122), (96, 66, 60), (78, 52, 50)
TEXT, TEXT_SHADOW, HINT = (255, 255, 255), (20, 20, 40), (210, 210, 235)


class WindowClosed(Exception):
    """Raised when the user closes the game window (or presses ESC) while watching an agent."""


@dataclass
class Hud:
    """Everything drawn on top of the world."""

    score: int = 0
    best: Optional[int] = None          # None = don't show it
    title: str = ""                     # big centred text (e.g. GAME OVER)
    subtitle: str = ""                  # small centred text
    info: str = ""                      # small text, top-left


class Renderer:
    """Draws a FlappyWorld + HUD into a pygame window."""

    def __init__(self, scale: int = S.SCALE, caption: str = "Pixel Flap"):
        pygame.init()
        self.scale = scale
        self.window = pygame.display.set_mode((S.WIDTH * scale, S.HEIGHT * scale))
        pygame.display.set_caption(caption)
        self.canvas = pygame.Surface((S.WIDTH, S.HEIGHT))
        self.clock = pygame.time.Clock()
        self.font_big = pygame.font.SysFont("arial,verdana,dejavusans", 42, bold=True)
        self.font_mid = pygame.font.SysFont("arial,verdana,dejavusans", 24, bold=True)
        self.font = pygame.font.SysFont("arial,verdana,dejavusans", 15, bold=True)
        self.background = self._make_background()
        self.bird_frames = [self._make_bird(i) for i in range(3)]
        rng = random.Random(3)
        self.clouds = [(rng.randint(0, S.WIDTH), rng.randint(40, 230), rng.uniform(0.7, 1.3))
                       for _ in range(4)]

    # ------------------------------------------------------------------ frame
    def draw(self, world: FlappyWorld, hud: Hud) -> None:
        """Render one frame and show it."""
        c = self.canvas
        c.blit(self.background, (0, 0))
        self._draw_clouds(world.frames)
        for pipe in world.pipes:
            self._draw_pipe(pipe)
        self._draw_ground(world.ground_offset)
        self._draw_bird(world)
        self._draw_hud(hud)
        if self.scale == 1:
            self.window.blit(c, (0, 0))
        else:
            pygame.transform.scale(c, self.window.get_size(), self.window)
        pygame.display.flip()

    def tick(self, fps: int) -> None:
        if fps > 0:
            self.clock.tick(fps)

    def quit_requested(self) -> bool:
        """Pump the event queue; True if the window was closed or ESC pressed."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN
                                             and event.key == pygame.K_ESCAPE):
                return True
        return False

    def close(self) -> None:
        pygame.quit()

    # ---------------------------------------------------------- static images
    @staticmethod
    def _lerp(a: Color, b: Color, t: float) -> Color:
        return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))

    def _make_background(self) -> pygame.Surface:
        surf = pygame.Surface((S.WIDTH, S.HEIGHT))
        for y in range(S.GROUND_Y):
            t = y / S.GROUND_Y
            for (t0, c0), (t1, c1) in zip(SKY_STOPS, SKY_STOPS[1:]):
                if t0 <= t <= t1:
                    pygame.draw.line(surf, self._lerp(c0, c1, (t - t0) / (t1 - t0)),
                                     (0, y), (S.WIDTH, y))
                    break
        rng = random.Random(7)
        for _ in range(45):                                    # stars
            x, y = rng.randint(0, S.WIDTH - 1), rng.randint(0, 190)
            shade = rng.randint(170, 255)
            surf.set_at((x, y), (shade, shade, shade))
        pygame.draw.circle(surf, (240, 235, 208), (225, 78), 24)            # moon
        for cx, cy, r in ((217, 70, 5), (232, 86, 4), (230, 68, 3)):
            pygame.draw.circle(surf, (222, 216, 188), (cx, cy), r)
        for k in range(2):                                     # two rows of hills
            base = S.GROUND_Y - 8 - 22 * k
            amp, phase = 20 - 6 * k, 1.3 * k
            points = [(0, S.GROUND_Y)]
            for x in range(0, S.WIDTH + 8, 8):
                points.append((x, base - amp * (0.55 + 0.45 * math.sin(x / 37.0 + phase))))
            points.append((S.WIDTH, S.GROUND_Y))
            pygame.draw.polygon(surf, self._lerp(HILL_COLOR, (96, 64, 120), 0.45 * k), points)
        return surf

    def _make_bird(self, frame: int) -> pygame.Surface:
        """A small teal bird, 30 x 24 pixels. ``frame`` 0/1/2 = wing up / middle / down."""
        s = pygame.Surface((S.BIRD_W, S.BIRD_H), pygame.SRCALPHA)
        body, belly, wing = (38, 166, 184), (178, 232, 226), (24, 108, 140)
        pygame.draw.polygon(s, (28, 120, 150), [(5, 12), (0, 7), (0, 17)])            # tail
        pygame.draw.polygon(s, (255, 150, 60), [(10, 6), (6, 0), (13, 4)])           # crest
        pygame.draw.polygon(s, (255, 190, 70), [(14, 5), (13, 0), (18, 4)])
        pygame.draw.ellipse(s, body, (3, 5, 23, 17))                                  # body
        pygame.draw.ellipse(s, belly, (8, 12, 15, 8))
        pygame.draw.polygon(s, (255, 176, 40), [(25, 10), (30, 13), (25, 16)])       # beak
        pygame.draw.circle(s, (255, 255, 255), (20, 10), 3)                           # eye
        pygame.draw.circle(s, (20, 20, 40), (21, 10), 1)
        if frame == 0:
            pygame.draw.polygon(s, wing, [(8, 13), (17, 13), (10, 4)])
        elif frame == 1:
            pygame.draw.ellipse(s, wing, (7, 11, 11, 5))
        else:
            pygame.draw.polygon(s, wing, [(8, 12), (17, 12), (11, 21)])
        return s

    # -------------------------------------------------------------- per frame
    def _draw_clouds(self, frames: int) -> None:
        for base_x, y, size in self.clouds:
            x = (base_x - frames * 0.25 * size) % (S.WIDTH + 120) - 60
            w, h = int(70 * size), int(16 * size)
            cloud = pygame.Surface((w + 20, h + 14), pygame.SRCALPHA)
            for dx, dy, ew, eh in ((0, 6, w, h), (w // 5, 0, w // 2, h), (w // 2, 3, w // 2, h)):
                pygame.draw.ellipse(cloud, (200, 190, 230, 110), (dx, dy, ew, eh))
            self.canvas.blit(cloud, (int(x), y))

    def _draw_pipe(self, pipe: Pipe) -> None:
        x = int(pipe.x)
        top_h, bottom_y = int(pipe.gap_top), int(pipe.gap_bottom)
        self._pillar(x, 0, top_h, cap_at_bottom=True)
        self._pillar(x, bottom_y, S.GROUND_Y - bottom_y, cap_at_bottom=False)

    def _pillar(self, x: int, y: int, height: int, cap_at_bottom: bool) -> None:
        c, w, cap_h = self.canvas, S.PIPE_WIDTH, 22
        if height <= 0:
            return
        pygame.draw.rect(c, PILLAR_BODY, (x, y, w, height))
        pygame.draw.rect(c, PILLAR_LIGHT, (x + 4, y, 6, height))
        pygame.draw.rect(c, PILLAR_DARK, (x + w - 10, y, 8, height))
        for row in range(y + 10, y + height, 24):                          # stone joints
            pygame.draw.line(c, PILLAR_DARK, (x, row), (x + w - 1, row), 2)
        cap_y = y + height - cap_h if cap_at_bottom else y
        cap = pygame.Rect(x - 3, cap_y, w + 6, cap_h)
        pygame.draw.rect(c, PILLAR_CAP, cap)
        pygame.draw.rect(c, PILLAR_LIGHT, (cap.x + 4, cap.y + 3, 6, cap_h - 6))
        pygame.draw.rect(c, PILLAR_OUTLINE, cap, 2)
        pygame.draw.rect(c, PILLAR_OUTLINE, (x, y, w, height), 2)

    def _draw_ground(self, offset: float) -> None:
        c, top = self.canvas, S.GROUND_Y
        pygame.draw.rect(c, GROUND_DIRT, (0, top, S.WIDTH, S.HEIGHT - top))
        for i in range(-2, S.WIDTH // 24 + 2):                             # scrolling stripes
            x = i * 24 - int(offset)
            pygame.draw.polygon(c, GROUND_STRIPE, [(x, top + 14), (x + 12, top + 14),
                                                   (x + 4, S.HEIGHT), (x - 8, S.HEIGHT)])
        pygame.draw.rect(c, GROUND_TOP, (0, top, S.WIDTH, 14))
        pygame.draw.line(c, (20, 70, 80), (0, top + 14), (S.WIDTH, top + 14), 2)
        pygame.draw.line(c, (96, 190, 190), (0, top), (S.WIDTH, top), 2)

    def _draw_bird(self, world: FlappyWorld) -> None:
        image = self.bird_frames[(world.frames // 5) % 3]
        tilt = max(-30.0, min(70.0, world.vy * 8.0))               # nose up when rising
        rotated = pygame.transform.rotate(image, -tilt)
        self.canvas.blit(rotated, rotated.get_rect(center=(S.BIRD_X, int(world.y))))

    def _text(self, font: pygame.font.Font, text: str, center: Tuple[int, int],
              color: Color = TEXT) -> None:
        shadow = font.render(text, True, TEXT_SHADOW)
        image = font.render(text, True, color)
        rect = image.get_rect(center=center)
        self.canvas.blit(shadow, rect.move(2, 2))
        self.canvas.blit(image, rect)

    def _draw_hud(self, hud: Hud) -> None:
        self._text(self.font_big, str(hud.score), (S.WIDTH // 2, 56))
        if hud.best is not None:
            self._text(self.font, f"BEST {hud.best}", (S.WIDTH - 46, 18), HINT)
        if hud.info:
            image = self.font.render(hud.info, True, HINT)
            self.canvas.blit(image, (8, 8))
        if hud.title:
            self._text(self.font_mid, hud.title, (S.WIDTH // 2, 190))
        if hud.subtitle:
            self._text(self.font, hud.subtitle, (S.WIDTH // 2, 226 if hud.title else 200), HINT)
