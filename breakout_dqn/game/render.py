"""pygame renderer: everything is drawn with code (gradients, glow, particles, ball trail).

The scene is drawn at 2x resolution and smooth-scaled to the window, which gives clean,
anti-aliased edges. ``draw`` only looks at a ``Breakout`` instance (plus a ``Hud``), so the same
renderer serves the human game and the agent viewer.
"""
import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional

import pygame

from game import settings as S

SS = 2                                          # supersampling factor
ROW_COLORS = ((255, 59, 92), (255, 107, 61), (255, 159, 28), (255, 210, 63),
              (123, 217, 87), (46, 230, 166), (53, 183, 255), (122, 108, 255))
BG_TOP, BG_BOTTOM = (14, 16, 38), (6, 7, 18)
HUD_TEXT, HUD_DIM = (232, 236, 255), (120, 128, 170)


class WindowClosed(Exception):
    """The user closed the window (or pressed Esc)."""


@dataclass
class Hud:
    score: int = 0
    best: int = 0
    title: str = ""             # big centred text, e.g. GAME OVER
    subtitle: str = ""
    info: str = ""              # small line at the bottom of the HUD


def _mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class _Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life", "color", "size")

    def __init__(self, x, y, color, rng):
        a = rng.uniform(0, math.tau)
        sp = rng.uniform(0.8, 4.2)
        self.x, self.y = x, y
        self.vx, self.vy = math.cos(a) * sp, math.sin(a) * sp - 0.8
        self.max_life = self.life = rng.randint(18, 34)
        self.color = color
        self.size = rng.uniform(1.6, 3.6)


class Renderer:
    def __init__(self, scale: float = 1.0, caption: str = "Pixel Breakout"):
        pygame.init()
        pygame.display.set_caption(caption)
        self.size = (max(1, int(S.W * scale)), max(1, int(S.H * scale)))
        self.screen = pygame.display.set_mode(self.size)
        self.canvas = pygame.Surface((S.W * SS, S.H * SS)).convert()
        self.clock = pygame.time.Clock()
        self.rng = random.Random(1)
        self.font_big = pygame.font.SysFont("arial", 34 * SS, bold=True)
        self.font_mid = pygame.font.SysFont("arial", 20 * SS, bold=True)
        self.font_small = pygame.font.SysFont("arial", 13 * SS)
        self.background = self._make_background()
        self.brick_sprites = [self._make_brick(c) for c in ROW_COLORS]
        self.ball_glow = self._make_glow(22, (255, 255, 255))
        self.paddle_glow = self._make_glow(46, (90, 200, 255))
        self.particles: List[_Particle] = []
        self.trail: Deque[tuple] = deque(maxlen=14)
        self._prev_bricks: Optional[List[int]] = None
        self._prev_hits = 0
        self._prev_lives = None
        self._prev_score = 0
        self.shake = 0.0
        self.paddle_flash = 0.0
        self.frame = 0

    # ------------------------------------------------------------- sprites
    def _make_background(self) -> "pygame.Surface":
        surf = pygame.Surface((S.W * SS, S.H * SS))
        h = S.H * SS
        for y in range(h):
            pygame.draw.line(surf, _mix(BG_TOP, BG_BOTTOM, y / h), (0, y), (S.W * SS, y))
        grid = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        for x in range(0, S.W, S.BRICK_W):
            pygame.draw.line(grid, (255, 255, 255, 9), (x * SS, 0), (x * SS, h))
        for y in range(S.BRICK_TOP % 20, S.H, 20):
            pygame.draw.line(grid, (255, 255, 255, 9), (0, y * SS), (S.W * SS, y * SS))
        surf.blit(grid, (0, 0))
        pygame.draw.line(surf, (60, 70, 130), (0, 64 * SS), (S.W * SS, 64 * SS), SS)
        return surf

    def _make_brick(self, color) -> "pygame.Surface":
        w, h = S.BRICK_W * SS, S.BRICK_H * SS
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        inset = SS
        rect = pygame.Rect(inset, inset, w - 2 * inset, h - 2 * inset)
        body = pygame.Surface(rect.size, pygame.SRCALPHA)
        for y in range(rect.h):
            t = y / max(1, rect.h - 1)
            pygame.draw.line(body, _mix(_mix(color, (255, 255, 255), 0.30), _mix(color, (0, 0, 0), 0.35), t),
                             (0, y), (rect.w, y))
        mask = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=4 * SS)
        body.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        surf.blit(body, rect.topleft)
        pygame.draw.line(surf, (255, 255, 255, 120), (rect.x + 4 * SS, rect.y + SS),
                         (rect.right - 4 * SS, rect.y + SS), SS)
        return surf

    @staticmethod
    def _make_glow(radius: int, color) -> "pygame.Surface":
        """A soft light spot on black; it is *added* to the scene (BLEND_RGB_ADD)."""
        r = radius * SS
        surf = pygame.Surface((2 * r, 2 * r))
        for i in range(r, 0, -2):
            k = 0.45 * (1 - i / r) ** 2
            pygame.draw.circle(surf, tuple(int(ch * k) for ch in color), (r, r), i)
        return surf

    # ------------------------------------------------------------- effects
    def _update_fx(self, g) -> None:
        if self._prev_bricks is None or g.score < self._prev_score or g.lives > (self._prev_lives or 0):
            self.particles.clear()
            self.trail.clear()
            self._prev_hits = 0
        if self._prev_bricks is not None and g.score >= self._prev_score:
            for i, (was, now) in enumerate(zip(self._prev_bricks, g.bricks)):
                if was and not now:
                    col, row = i % S.BRICK_COLS, i // S.BRICK_COLS
                    cx = col * S.BRICK_W + S.BRICK_W / 2
                    cy = S.BRICK_TOP + row * S.BRICK_H + S.BRICK_H / 2
                    for _ in range(14):
                        self.particles.append(_Particle(cx + self.rng.uniform(-14, 14), cy, ROW_COLORS[row], self.rng))
                    self.shake = max(self.shake, 0.25)
        if g.hits > self._prev_hits:
            self.paddle_flash = 1.0
        if self._prev_lives is not None and g.lives < self._prev_lives:
            self.shake = 1.0
        self._prev_bricks = g.bricks[:]
        self._prev_hits = g.hits
        self._prev_lives = g.lives
        self._prev_score = g.score
        if not g.serving:
            self.trail.append((g.x, g.y))
        else:
            self.trail.clear()
        alive = []
        for p in self.particles:
            p.x += p.vx
            p.y += p.vy
            p.vy += 0.18
            p.life -= 1
            if p.life > 0:
                alive.append(p)
        self.particles = alive
        self.shake *= 0.86
        self.paddle_flash *= 0.84

    # ------------------------------------------------------------- drawing
    def draw(self, game, hud: Optional[Hud] = None) -> None:
        hud = hud or Hud()
        self.frame += 1
        self._update_fx(game)
        c = self.canvas
        c.blit(self.background, (0, 0))

        for i, present in enumerate(game.bricks):
            if present:
                col, row = i % S.BRICK_COLS, i // S.BRICK_COLS
                c.blit(self.brick_sprites[row], (col * S.BRICK_W * SS, (S.BRICK_TOP + row * S.BRICK_H) * SS))

        # trail
        n = len(self.trail)
        for k, (tx, ty) in enumerate(self.trail):
            t = (k + 1) / (n + 1)
            pygame.draw.circle(c, _mix((20, 30, 60), (150, 210, 255), t),
                               (int(tx * SS), int(ty * SS)), max(1, int(S.BALL_R * SS * (0.35 + 0.5 * t))))

        # paddle
        half = game.paddle_w / 2
        pr = pygame.Rect(int((game.paddle_x - half) * SS), int(S.PADDLE_Y * SS),
                         int(game.paddle_w * SS), int(S.PADDLE_H * SS))
        if self.paddle_flash > 0.02:
            glow = self.paddle_glow.copy()
            v = int(255 * min(1.0, self.paddle_flash))
            glow.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
            c.blit(glow, (pr.centerx - glow.get_width() // 2, pr.centery - glow.get_height() // 2),
                   special_flags=pygame.BLEND_RGB_ADD)
        body_top = _mix((140, 215, 255), (255, 255, 255), self.paddle_flash * 0.6)
        pygame.draw.rect(c, (30, 70, 120), pr.move(0, 2 * SS), border_radius=7 * SS)
        pygame.draw.rect(c, _mix(body_top, (40, 110, 190), 0.55), pr, border_radius=7 * SS)
        top = pygame.Rect(pr.x + 2 * SS, pr.y + SS, pr.w - 4 * SS, pr.h // 2)
        pygame.draw.rect(c, body_top, top, border_radius=5 * SS)

        # ball
        bx, by = int(game.x * SS), int(game.y * SS)
        c.blit(self.ball_glow, (bx - self.ball_glow.get_width() // 2, by - self.ball_glow.get_height() // 2),
               special_flags=pygame.BLEND_RGB_ADD)
        pygame.draw.circle(c, (255, 255, 255), (bx, by), int(S.BALL_R * SS))
        pygame.draw.circle(c, (190, 225, 255), (bx + SS, by + SS), int(S.BALL_R * SS * 0.55))

        # particles
        for p in self.particles:
            a = p.life / p.max_life
            pygame.draw.circle(c, _mix((10, 10, 20), p.color, a), (int(p.x * SS), int(p.y * SS)),
                               max(1, int(p.size * SS * (0.4 + 0.6 * a))))

        self._draw_hud(game, hud)
        if hud.title:
            self._draw_banner(hud)

        sx = sy = 0
        if self.shake > 0.03:
            sx = int(self.rng.uniform(-1, 1) * 6 * self.shake)
            sy = int(self.rng.uniform(-1, 1) * 6 * self.shake)
        frame = pygame.transform.smoothscale(c, self.size)
        self.screen.fill((0, 0, 0))
        self.screen.blit(frame, (sx, sy))
        pygame.display.flip()

    def _text(self, font, text, color, pos, anchor="topleft") -> None:
        img = font.render(text, True, color)
        rect = img.get_rect(**{anchor: (pos[0] * SS, pos[1] * SS)})
        self.canvas.blit(img, rect)

    def _draw_hud(self, game, hud: Hud) -> None:
        self._text(self.font_small, "SCORE", HUD_DIM, (16, 10))
        self._text(self.font_big, f"{max(hud.score, 0):,}", HUD_TEXT, (16, 22))
        self._text(self.font_small, "BEST", HUD_DIM, (S.W / 2 + 10, 10))
        self._text(self.font_mid, f"{max(hud.best, 0):,}", HUD_TEXT, (S.W / 2 + 10, 26))
        self._text(self.font_small, f"WALL {game.walls + 1}", HUD_DIM, (S.W - 16, 10), "topright")
        for i in range(game.start_lives):
            x, y = S.W - 24 - i * 22, 44
            color = (255, 80, 110) if i < game.lives else (50, 54, 84)
            pygame.draw.circle(self.canvas, color, (x * SS, y * SS), 7 * SS)
            pygame.draw.circle(self.canvas, _mix(color, (255, 255, 255), 0.45), ((x - 2) * SS, (y - 2) * SS), 2 * SS)
        if hud.info:
            self._text(self.font_small, hud.info, HUD_DIM, (16, 50))

    def _draw_banner(self, hud: Hud) -> None:
        shade = pygame.Surface(self.canvas.get_size(), pygame.SRCALPHA)
        pygame.draw.rect(shade, (0, 0, 0, 150), pygame.Rect(0, 250 * SS, S.W * SS, 130 * SS))
        self.canvas.blit(shade, (0, 0))
        self._text(self.font_big, hud.title, (255, 255, 255), (S.W / 2, 290), "center")
        if hud.subtitle:
            self._text(self.font_mid, hud.subtitle, HUD_DIM, (S.W / 2, 336), "center")

    # --------------------------------------------------------------- window
    def tick(self, fps: int) -> None:
        self.clock.tick(fps)

    def quit_requested(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return True
        return False

    def close(self) -> None:
        pygame.quit()
