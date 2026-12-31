"""pygame drawing code. Every picture is made from code (no image files): an original
night-side moonscape with a distant blue planet, a twinkling sky and a small grey lander."""
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pygame

from game import settings as S
from game.world import LunarWorld

Color = Tuple[int, int, int]

SKY_TOP, SKY_BOTTOM = (6, 8, 26), (30, 24, 62)
GROUND, GROUND_EDGE, GROUND_DARK = (88, 84, 96), (158, 152, 168), (66, 62, 76)
PAD, PAD_STRIPE = (64, 168, 156), (30, 96, 92)
HULL, HULL_LIGHT, HULL_OUTLINE = (206, 210, 222), (236, 240, 248), (56, 62, 84)
WINDOW_COLOR, METAL = (96, 176, 232), (116, 118, 134)
FLAME_OUTER, FLAME_INNER = (255, 140, 40), (255, 236, 150)
TEXT, TEXT_SHADOW, HINT = (240, 244, 250), (6, 8, 20), (170, 184, 210)
GOOD, BAD = (120, 230, 150), (255, 110, 100)


class WindowClosed(Exception):
    """Raised when the user closes the game window (or presses ESC) while watching an agent."""


@dataclass
class Hud:
    """Everything drawn on top of the world."""

    score: int = 0
    best: Optional[int] = None          # None = don't show it
    title: str = ""                     # big centred text (e.g. LANDED!)
    subtitle: str = ""                  # small centred text
    info: str = ""                      # small text, top-right


def _lerp(a: Color, b: Color, t: float) -> Color:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class Renderer:
    """Draws a LunarWorld + HUD into a pygame window."""

    def __init__(self, scale: float = 1.0, caption: str = "Pixel Lander"):
        pygame.init()
        self.px = S.PIXELS_PER_UNIT
        self.size = (int(S.WIDTH * self.px), int(S.HEIGHT * self.px))
        self.scale = float(scale)
        self.window = pygame.display.set_mode((int(self.size[0] * self.scale),
                                               int(self.size[1] * self.scale)))
        pygame.display.set_caption(caption)
        self.canvas = pygame.Surface(self.size)
        self.clock = pygame.time.Clock()
        self.frame = 0
        self.font_big = pygame.font.SysFont("arial,verdana,dejavusans", 46, bold=True)
        self.font_mid = pygame.font.SysFont("arial,verdana,dejavusans", 22, bold=True)
        self.font = pygame.font.SysFont("arial,verdana,dejavusans", 15, bold=True)
        rng = random.Random(7)
        self.stars = [(rng.randrange(self.size[0]), rng.randrange(int(self.size[1] * 0.8)),
                       rng.choice((1, 1, 2)), rng.uniform(0, 6.28)) for _ in range(110)]
        self.background = self._make_background()
        self.particles: List[list] = []        # [x, y, vx, vy, life, max_life, color, size]
        self._terrain_key = None
        self._terrain_surface: Optional[pygame.Surface] = None
        self._last_frames = 0
        self._exploded = False

    # ------------------------------------------------------------------ public
    def draw(self, world: LunarWorld, hud: Hud) -> None:
        if world.frames < self._last_frames:                     # a new flight started
            self.particles.clear()
            self._exploded = False
        self._last_frames = world.frames
        c = self.canvas
        c.blit(self.background, (0, 0))
        self._draw_stars()
        self._ensure_terrain(world)
        c.blit(self._terrain_surface, (0, 0))
        self._draw_pad_lights(world)
        self._update_particles(world)
        self._draw_lander(world)
        self._draw_hud(world, hud)
        if self.scale == 1.0:
            self.window.blit(c, (0, 0))
        else:
            pygame.transform.scale(c, self.window.get_size(), self.window)
        pygame.display.flip()

    def tick(self, fps: int) -> None:
        self.frame += 1
        self.clock.tick(fps)

    def quit_requested(self) -> bool:
        quit_now = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN
                                             and event.key == pygame.K_ESCAPE):
                quit_now = True
        return quit_now

    def close(self) -> None:
        pygame.quit()

    # -------------------------------------------------------------- coordinates
    def _p(self, x: float, y: float) -> Tuple[int, int]:
        return int(x * self.px), int((S.HEIGHT - y) * self.px)

    @staticmethod
    def _body(world: LunarWorld, lx: float, ly: float) -> Tuple[float, float]:
        """A point given in the lander's own frame -> world coordinates."""
        s, c = math.sin(world.angle), math.cos(world.angle)
        return world.x + lx * c + ly * s, world.y - lx * s + ly * c

    def _bp(self, world: LunarWorld, lx: float, ly: float) -> Tuple[int, int]:
        return self._p(*self._body(world, lx, ly))

    # -------------------------------------------------------------- background
    def _make_background(self) -> pygame.Surface:
        w, h = self.size
        surface = pygame.Surface(self.size)
        for y in range(h):
            pygame.draw.line(surface, _lerp(SKY_TOP, SKY_BOTTOM, y / h), (0, y), (w, y))
        cx, cy, r = int(w * 0.8), int(h * 0.2), 46            # a distant blue planet
        pygame.draw.circle(surface, (36, 84, 150), (cx, cy), r)
        pygame.draw.circle(surface, (52, 130, 120), (cx - 14, cy - 8), 18)
        pygame.draw.circle(surface, (52, 130, 120), (cx + 18, cy + 14), 12)
        pygame.draw.circle(surface, (210, 230, 250), (cx - 20, cy - 24), 10)
        shade = pygame.Surface((2 * r, 2 * r), pygame.SRCALPHA)
        pygame.draw.circle(shade, (0, 0, 20, 110), (r + 18, r + 10), r)
        mask = pygame.Surface((2 * r, 2 * r), pygame.SRCALPHA)
        pygame.draw.circle(mask, (255, 255, 255, 255), (r, r), r)
        shade.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        surface.blit(shade, (cx - r, cy - r))
        return surface

    def _draw_stars(self) -> None:
        for x, y, r, phase in self.stars:
            level = 150 + int(90 * math.sin(self.frame / 25.0 + phase))
            pygame.draw.circle(self.canvas, (level, level, min(255, level + 20)), (x, y), r)

    def _ensure_terrain(self, world: LunarWorld) -> None:
        key = tuple(round(h, 4) for h in world.terrain.heights)
        if key == self._terrain_key:
            return
        self._terrain_key = key
        t = world.terrain
        w, h = self.size
        surface = pygame.Surface(self.size, pygame.SRCALPHA)
        top = [self._p(x, y) for x, y in t.points()]
        pygame.draw.polygon(surface, GROUND, top + [(w, h), (0, h)])
        rng = random.Random(hash(key) & 0xFFFF)
        for _ in range(16):                                    # craters under the surface
            cx = rng.randrange(w)
            ground_y = self._p(0, t.height(cx / self.px))[1]
            cy = rng.randrange(ground_y + 12, h) if ground_y + 12 < h else h - 4
            rx = rng.randrange(10, 34)
            pygame.draw.ellipse(surface, GROUND_DARK, (cx - rx, cy - rx // 4, rx * 2, rx // 2))
        pygame.draw.lines(surface, GROUND_EDGE, False, top, 3)
        left, right = self._p(t.pad_left, t.pad_y), self._p(t.pad_right, t.pad_y)
        pad = pygame.Rect(left[0], left[1] - 2, right[0] - left[0], 9)
        pygame.draw.rect(surface, PAD, pad, border_radius=3)
        for sx in range(pad.left + 6, pad.right - 6, 14):
            pygame.draw.rect(surface, PAD_STRIPE, (sx, pad.top + 2, 7, 5))
        self._terrain_surface = surface

    def _draw_pad_lights(self, world: LunarWorld) -> None:
        t = world.terrain
        on = (self.frame // 12) % 2 == 0
        for x in (t.pad_left, t.pad_right):
            px, py = self._p(x, t.pad_y)
            pygame.draw.line(self.canvas, METAL, (px, py - 2), (px, py - 14), 2)
            pygame.draw.circle(self.canvas, (255, 90, 80) if on else (120, 40, 40), (px, py - 16), 4)

    # ---------------------------------------------------------------- particles
    def _update_particles(self, world: LunarWorld) -> None:
        rng = random
        if world.main_on:
            for _ in range(3):
                ex, ey = self._body(world, rng.uniform(-0.12, 0.12), -0.8)
                dx, dy = -math.sin(world.angle), -math.cos(world.angle)
                speed = rng.uniform(3.5, 6.0)
                self.particles.append([ex, ey, world.vx + dx * speed + rng.uniform(-0.6, 0.6),
                                       world.vy + dy * speed + rng.uniform(-0.6, 0.6),
                                       0.0, rng.uniform(0.25, 0.5), FLAME_OUTER, 3])
        for on, lx in ((world.left_on, 0.55), (world.right_on, -0.55)):
            if on:
                ex, ey = self._body(world, lx, 0.1)
                dx, dy = -math.sin(world.angle), -math.cos(world.angle)
                self.particles.append([ex, ey, world.vx + dx * 3.0 + rng.uniform(-0.4, 0.4),
                                       world.vy + dy * 3.0 + rng.uniform(-0.4, 0.4),
                                       0.0, 0.2, (210, 230, 255), 2])
        if world.outcome == "crash" and not self._exploded:
            self._exploded = True
            for _ in range(70):
                a, sp = rng.uniform(0, 6.28), rng.uniform(0.5, 4.5)
                self.particles.append([world.x, world.y, math.cos(a) * sp, math.sin(a) * sp + 1.0,
                                       0.0, rng.uniform(0.5, 1.4),
                                       rng.choice((FLAME_OUTER, FLAME_INNER, (200, 60, 40),
                                                   (90, 90, 100))), rng.randrange(2, 6)])
        dt = 1.0 / S.FPS
        alive = []
        for p in self.particles:
            p[4] += dt
            if p[4] >= p[5]:
                continue
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[3] -= 0.6 * S.GRAVITY * dt
            fade = p[4] / p[5]
            color = _lerp(p[6], (60, 50, 70), fade)
            pygame.draw.circle(self.canvas, color, self._p(p[0], p[1]), max(1, int(p[7] * (1 - fade * 0.6))))
            alive.append(p)
        self.particles = alive[-400:]

    # ------------------------------------------------------------------ lander
    def _draw_lander(self, world: LunarWorld) -> None:
        crashed = world.outcome == "crash"
        hull, light = ((110, 100, 104), (140, 128, 130)) if crashed else (HULL, HULL_LIGHT)
        bp = lambda lx, ly: self._bp(world, lx, ly)                 # noqa: E731
        if world.main_on:                                           # main flame
            length = 0.7 + 0.35 * math.sin(self.frame * 1.7) ** 2 + random.uniform(0, 0.15)
            pygame.draw.polygon(self.canvas, FLAME_OUTER, [bp(-0.22, -0.74), bp(0.22, -0.74),
                                                           bp(0.0, -0.74 - length)])
            pygame.draw.polygon(self.canvas, FLAME_INNER, [bp(-0.11, -0.74), bp(0.11, -0.74),
                                                           bp(0.0, -0.74 - length * 0.6)])
        for on, lx in ((world.left_on, 0.55), (world.right_on, -0.55)):    # rotation puffs
            if on:
                pygame.draw.polygon(self.canvas, (210, 230, 255),
                                    [bp(lx - 0.07, 0.08), bp(lx + 0.07, 0.08), bp(lx, -0.3)])
        for sign in (-1, 1):                                        # legs and foot pads
            pygame.draw.line(self.canvas, METAL, bp(sign * 0.3, -0.3), bp(sign * S.FOOT_X, S.FOOT_Y), 4)
            pygame.draw.line(self.canvas, HULL_OUTLINE, bp(sign * (S.FOOT_X - 0.16), S.FOOT_Y),
                             bp(sign * (S.FOOT_X + 0.18), S.FOOT_Y), 4)
        pygame.draw.polygon(self.canvas, METAL, [bp(-0.2, -0.45), bp(0.2, -0.45),
                                                 bp(0.3, -0.76), bp(-0.3, -0.76)])
        octagon = [bp(0.52 * math.cos(math.pi / 8 + k * math.pi / 4),
                      0.52 * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]
        pygame.draw.polygon(self.canvas, hull, octagon)
        pygame.draw.polygon(self.canvas, HULL_OUTLINE, octagon, 2)
        pygame.draw.polygon(self.canvas, light, [bp(-0.4, 0.2), bp(-0.2, 0.42), bp(0.2, 0.42),
                                                 bp(0.05, 0.2)])
        pygame.draw.circle(self.canvas, (60, 60, 70) if crashed else WINDOW_COLOR, bp(0.0, 0.06),
                           int(self.px * 0.19))
        pygame.draw.line(self.canvas, HULL_OUTLINE, bp(0.0, 0.5), bp(0.0, 0.85), 2)       # antenna
        pygame.draw.circle(self.canvas, (255, 90, 80), bp(0.0, 0.88), 3)

    # --------------------------------------------------------------------- HUD
    def _text(self, font: pygame.font.Font, text: str, center: Tuple[int, int],
              color: Color = TEXT) -> None:
        shadow = font.render(text, True, TEXT_SHADOW)
        label = font.render(text, True, color)
        rect = label.get_rect(center=center)
        self.canvas.blit(shadow, rect.move(2, 2))
        self.canvas.blit(label, rect)

    def _gauge(self, label: str, value: str, ok: bool, row: int) -> None:
        y = 14 + row * 22
        self.canvas.blit(self.font.render(label, True, HINT), (14, y))
        text = self.font.render(value, True, GOOD if ok else BAD)
        self.canvas.blit(text, (110, y))

    def _draw_hud(self, world: LunarWorld, hud: Hud) -> None:
        w = self.size[0]
        panel = pygame.Surface((190, 100), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 90))
        self.canvas.blit(panel, (6, 6))
        self._gauge("SIDE SPEED", f"{world.vx:+.2f}", abs(world.vx) <= S.MAX_LAND_VX, 0)
        self._gauge("FALL SPEED", f"{-world.vy:+.2f}", abs(world.vy) <= S.MAX_LAND_VY, 1)
        self._gauge("TILT", f"{math.degrees(world.angle):+.0f} deg",
                    abs(world.angle) <= S.MAX_LAND_ANGLE, 2)
        self._gauge("HEIGHT", f"{max(0.0, world.height_above_ground() - 0.7):.1f}", True, 3)
        score = self.font_mid.render(f"SCORE {hud.score}", True, TEXT)
        self.canvas.blit(score, (w - score.get_width() - 14, 10))
        small = f"BEST {hud.best}" if hud.best is not None else hud.info
        if small:
            text = self.font.render(small, True, HINT)
            self.canvas.blit(text, (w - text.get_width() - 14, 40))
        if hud.best is not None and hud.info:
            text = self.font.render(hud.info, True, HINT)
            self.canvas.blit(text, (w - text.get_width() - 14, 60))
        if hud.title:
            shade = pygame.Surface((w, 110), pygame.SRCALPHA)
            shade.fill((0, 0, 0, 120))
            mid = self.size[1] // 3
            self.canvas.blit(shade, (0, mid - 55))
            self._text(self.font_big, hud.title, (w // 2, mid - 12))
            if hud.subtitle:
                self._text(self.font, hud.subtitle, (w // 2, mid + 28), HINT)
