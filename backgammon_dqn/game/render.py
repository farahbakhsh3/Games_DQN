"""pygame renderer for backgammon: a wooden board, triangles, glossy checkers, shaded dice.

Everything is drawn in code. The scene is drawn at 2x and smooth-scaled to the window.
The board is always shown from the agent's side: the agent's home is bottom-right.
"""
import math
from dataclasses import dataclass
from typing import Optional, Sequence

import pygame

from game import settings as S
from game.backgammon import Position

SS = 2
W, H = 1040, 640
LEFT = 30                              # left edge of the playing field
PT_W = 72                              # width of one triangle
BAR_W = 60
BAR_X0 = LEFT + 6 * PT_W               # the bar between the two halves
BAR_X1 = BAR_X0 + BAR_W
FIELD_R = BAR_X1 + 6 * PT_W            # right edge of the playing field
OFF_X0, OFF_X1 = FIELD_R + 8, W - 14   # bear-off tray
RADIUS = 26
TOP_Y, BOT_Y = 50, H - 50              # the baseline of the top / bottom triangles
PT_H = 250
WOOD_A, WOOD_B = (120, 74, 38), (84, 48, 24)
FELT = (30, 96, 72)
TRI_A, TRI_B = (196, 140, 84), (110, 60, 36)
MINE = ((246, 240, 226), (200, 190, 170))      # light checkers
OPP = ((58, 60, 72), (20, 20, 28))             # dark checkers
HUD_TEXT, HUD_DIM, GOLD = (250, 244, 230), (210, 190, 160), (255, 214, 102)
OFF = -1                               # target index for bearing off


@dataclass
class Hud:
    title: str = ""
    subtitle: str = ""
    info: str = ""
    wins: int = 0
    losses: int = 0


def _col_x(k: int) -> float:
    return LEFT + k * PT_W + PT_W / 2 + (BAR_W if k >= 6 else 0)


def point_xy(index: int):
    """Centre of the base of point ``index`` (agent frame) and the direction the stack grows."""
    if index >= 12:                              # top row, left to right: 12 .. 23
        k = index - 12
        return _col_x(k), TOP_Y, +1
    k = 11 - index                               # bottom row, left to right: 11 .. 0
    return _col_x(k), BOT_Y, -1


def target_xy(index: int):
    if index == S.BAR:
        return (BAR_X0 + BAR_X1) / 2, H / 2
    if index == OFF:
        return (OFF_X0 + OFF_X1) / 2, H - 120
    return point_xy(index)[0], point_xy(index)[1]


def hit_test(x: float, y: float) -> Optional[int]:
    """The agent-frame target under a window position (in logical pixels), or None."""
    if BAR_X0 <= x <= BAR_X1 and H / 2 - 60 <= y <= H / 2 + 60:
        return S.BAR
    if OFF_X0 <= x <= OFF_X1 and H / 2 <= y <= H - 40:
        return OFF
    best, best_d = None, 1e9
    for i in range(S.POINTS):
        px, py, _ = point_xy(i)
        in_x = px - PT_W / 2 <= x <= px + PT_W / 2
        in_y = (py <= y <= py + PT_H) if py == TOP_Y else (py - PT_H <= y <= py)
        if in_x and in_y:
            d = abs(x - px)
            if d < best_d:
                best, best_d = i, d
    return best


class Renderer:
    def __init__(self, scale: float = 1.0, caption: str = "Backgammon"):
        pygame.init()
        pygame.display.set_caption(f"{caption}  [layout v3]")
        print(f"[render] layout v3 loaded from {__file__}")
        self.size = (max(1, int(W * scale)), max(1, int(H * scale)))
        self.screen = pygame.display.set_mode(self.size)
        self.canvas = pygame.Surface((W * SS, H * SS))
        self.clock = pygame.time.Clock()
        self.font_big = pygame.font.SysFont("arial", 30 * SS, bold=True)
        self.font_mid = pygame.font.SysFont("arial", 18 * SS, bold=True)
        self.font_small = pygame.font.SysFont("arial", 15 * SS)
        self.font_count = pygame.font.SysFont("arial", 14 * SS, bold=True)
        self.background = self._make_background()
        self.frame = 0

    # --------------------------------------------------------------- sprites
    @staticmethod
    def _gradient(size, top, bottom, vertical=True):
        surf = pygame.Surface(size)
        n = size[1] if vertical else size[0]
        for k in range(n):
            t = k / max(1, n - 1)
            col = tuple(int(top[c] + (bottom[c] - top[c]) * t) for c in range(3))
            if vertical:
                pygame.draw.line(surf, col, (0, k), (size[0], k))
            else:
                pygame.draw.line(surf, col, (k, 0), (k, size[1]))
        return surf

    def _make_background(self):
        surf = self._gradient((W * SS, H * SS), WOOD_A, WOOD_B)
        top, bot = 50, H - 50
        pygame.draw.rect(surf, (60, 34, 16), (10 * SS, 10 * SS, (W - 20) * SS, (H - 20) * SS), 6 * SS,
                         border_radius=18 * SS)
        for x0, x1 in ((LEFT, BAR_X0), (BAR_X1, FIELD_R)):
            felt = self._gradient(((x1 - x0) * SS, (bot - top) * SS), FELT, (18, 60, 44))
            surf.blit(felt, (x0 * SS, top * SS))
        # bear-off tray
        pygame.draw.rect(surf, (60, 34, 16), (OFF_X0 * SS, top * SS, (OFF_X1 - OFF_X0) * SS, (bot - top) * SS),
                         border_radius=8 * SS)
        pygame.draw.rect(surf, (40, 22, 10), (OFF_X0 * SS, (H / 2 - 3) * SS, (OFF_X1 - OFF_X0) * SS, 6 * SS))
        for i in range(S.POINTS):
            px, py, d = point_xy(i)
            k = (i - 12) if i >= 12 else (11 - i)
            col = TRI_A if k % 2 == 0 else TRI_B
            base = top if d > 0 else bot
            tip = base + d * PT_H
            pts = [((px - PT_W / 2 + 2) * SS, base * SS), ((px + PT_W / 2 - 2) * SS, base * SS), (px * SS, tip * SS)]
            pygame.draw.polygon(surf, col, pts)
            pygame.draw.polygon(surf, (60, 34, 16), pts, SS)
        pygame.draw.rect(surf, (72, 40, 20), (BAR_X0 * SS, 30 * SS, BAR_W * SS, (H - 60) * SS))
        pygame.draw.rect(surf, (40, 22, 10), (BAR_X0 * SS, 30 * SS, BAR_W * SS, (H - 60) * SS), 2 * SS)
        return surf

    @staticmethod
    def _checker(color, rim, radius):
        r = radius * SS
        surf = pygame.Surface((2 * r + 2 * SS, 2 * r + 2 * SS), pygame.SRCALPHA)
        c = (r + SS, r + SS)
        pygame.draw.circle(surf, (0, 0, 0, 90), (c[0] + SS, c[1] + 2 * SS), r)
        pygame.draw.circle(surf, rim, c, r)
        pygame.draw.circle(surf, color, c, r - 2 * SS)
        pygame.draw.circle(surf, tuple(min(255, v + 40) for v in color), (c[0] - r // 3, c[1] - r // 3), r // 4)
        return surf

    # ----------------------------------------------------------------- draw
    def draw(self, p: Position, rem: Sequence[int] = (), hud: Optional[Hud] = None,
             selected: Optional[int] = None, targets: Sequence[int] = ()) -> None:
        hud = hud or Hud()
        self.frame += 1
        c = self.canvas
        c.blit(self.background, (0, 0))
        radius = RADIUS
        ch_mine = self._checker(MINE[0], MINE[1], radius)
        ch_opp = self._checker(OPP[0], OPP[1], radius)
        for i, n in enumerate(p.board):
            if n == 0:
                continue
            px, py, d = point_xy(i)
            sprite = ch_mine if n > 0 else ch_opp
            cnt = abs(n)
            step = min(2 * radius - 2, (PT_H - 2 * radius - 6) / max(1, cnt - 1))
            for k in range(cnt):
                y = py + d * (radius + 4 + step * k)
                self._stack(sprite, px, y)
            if cnt > 5:
                y = py + d * (radius + 4 + step * (cnt - 1))
                self._text(self.font_count, str(cnt), (255, 80, 60), (px, y), "center")
        cx = (BAR_X0 + BAR_X1) / 2
        for k in range(p.bar):
            self._stack(ch_mine, cx, H / 2 + 36 + 2 * radius * k)
        for k in range(p.opp_bar):
            self._stack(ch_opp, cx, H / 2 - 36 - 2 * radius * k)
        ox, ow = (OFF_X0 + OFF_X1) / 2, OFF_X1 - OFF_X0 - 16
        for k in range(p.off):
            r = pygame.Rect(0, 0, ow * SS, 12 * SS)
            r.center = (int(ox * SS), int((H - 56 - 15 * k) * SS))
            pygame.draw.rect(c, MINE[1], r, border_radius=3 * SS)
            pygame.draw.rect(c, MINE[0], r.inflate(-3 * SS, -4 * SS), border_radius=3 * SS)
        for k in range(p.opp_off):
            r = pygame.Rect(0, 0, ow * SS, 12 * SS)
            r.center = (int(ox * SS), int((56 + 15 * k) * SS))
            pygame.draw.rect(c, OPP[1], r, border_radius=3 * SS)
            pygame.draw.rect(c, OPP[0], r.inflate(-3 * SS, -4 * SS), border_radius=3 * SS)
        for t in targets:
            x, y = target_xy(t)
            if t == OFF:
                y = H / 2 + 120
            elif t != S.BAR:
                y += point_xy(t)[2] * (RADIUS + 4)
            ring = pygame.Surface((2 * 30 * SS, 2 * 30 * SS), pygame.SRCALPHA)
            pygame.draw.circle(ring, (255, 230, 80, 255), (30 * SS, 30 * SS), 28 * SS, 5 * SS)
            c.blit(ring, (int((x - 30) * SS), int((y - 30) * SS)))
        if selected is not None:
            x, y = target_xy(selected)
            if selected != S.BAR and selected != OFF:
                y += point_xy(selected)[2] * (RADIUS + 4)
            pygame.draw.circle(c, GOLD, (int(x * SS), int(y * SS)), (RADIUS + 4) * SS, 3 * SS)
        self._dice(rem)
        self._hud(p, hud)
        if hud.title:
            self._banner(hud)
        frame = pygame.transform.smoothscale(c, self.size)
        self.screen.blit(frame, (0, 0))
        pygame.display.flip()

    def _stack(self, sprite, x, y):
        """Blit a checker sprite centred on (x, y), given in logical pixels (the canvas is SS times larger)."""
        self.canvas.blit(sprite, (int(x * SS - sprite.get_width() / 2), int(y * SS - sprite.get_height() / 2)))

    def _dice(self, rem):
        n = min(4, len(rem))
        if not n:
            return
        size, gap = 34, 10
        cx = (BAR_X1 + FIELD_R) / 2
        x0 = cx - (n * size + (n - 1) * gap) / 2
        for k in range(n):
            self._die(x0 + k * (size + gap), H / 2 - size / 2, rem[k], size)

    def _die(self, x, y, v, size=34):
        s = size * SS
        surf = self._gradient((s, s), (255, 255, 255), (214, 210, 200), vertical=True)
        pygame.draw.rect(surf, (80, 70, 60), surf.get_rect(), SS, border_radius=5 * SS)
        spots = {1: [(0.5, 0.5)], 2: [(0.25, 0.25), (0.75, 0.75)], 3: [(0.25, 0.25), (0.5, 0.5), (0.75, 0.75)],
                 4: [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)],
                 5: [(0.25, 0.25), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0.75, 0.75)],
                 6: [(0.25, 0.2), (0.75, 0.2), (0.25, 0.5), (0.75, 0.5), (0.25, 0.8), (0.75, 0.8)]}
        for fx, fy in spots.get(v, []):
            pygame.draw.circle(surf, (30, 26, 22), (int(fx * s), int(fy * s)), int(s * 0.08))
        self.canvas.blit(surf, (int(x * SS), int(y * SS)))

    def _text(self, font, text, color, pos, anchor="topleft"):
        img = font.render(text, True, color)
        rect = img.get_rect(**{anchor: (int(pos[0] * SS), int(pos[1] * SS))})
        self.canvas.blit(img, rect)

    def _hud(self, p: Position, hud: Hud):
        self._text(self.font_small, f"you: {p.pips()} pips · off {p.off}", HUD_TEXT, (40, 14))
        self._text(self.font_small, f"opponent: {p.opp_pips()} pips · off {p.opp_off}", HUD_TEXT, (40, 30))
        self._text(self.font_small, f"score  you {hud.wins}  -  {hud.losses} opponent", HUD_DIM, (W - 40, 14), "topright")
        if hud.info:
            self._text(self.font_small, hud.info, HUD_DIM, (W / 2, H - 10), "midbottom")

    def _banner(self, hud: Hud):
        shade = pygame.Surface(self.canvas.get_size(), pygame.SRCALPHA)
        pygame.draw.rect(shade, (0, 0, 0, 170), pygame.Rect(0, (H / 2 - 60) * SS, W * SS, 120 * SS))
        self.canvas.blit(shade, (0, 0))
        self._text(self.font_big, hud.title, (255, 255, 255), (W / 2, H / 2 - 28), "center")
        if hud.subtitle:
            self._text(self.font_mid, hud.subtitle, HUD_DIM, (W / 2, H / 2 + 22), "center")

    # --------------------------------------------------------------- window
    def tick(self, fps: int) -> None:
        self.clock.tick(fps)

    def events(self):
        return pygame.event.get()

    def close(self) -> None:
        pygame.quit()


class WindowClosed(Exception):
    """The user closed the window (or pressed Esc)."""
