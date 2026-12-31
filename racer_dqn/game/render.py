"""pygame drawing code. Every picture is made from code (no image files): a pseudo-3D road with
bends and hills, traffic, roadside trees, mountains, day / dusk / night, fog and snow. The picture
is drawn at 320x240 and scaled up, which gives it a chunky pixel look (and keeps it fast)."""
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pygame

from game import settings as S
from game.world import RaceWorld

Color = Tuple[int, int, int]
W, H = S.PIXELS
HORIZON = S.HORIZON_Y
K = 6.0 * (H - 1 - HORIZON)          # depth of scanline y is K / (y - HORIZON); the bottom row is 6 m
FOCAL = 120.0                        # pixels per metre at 1 m depth
Z_CAMERA = 6.0                       # the camera is 6 m behind the nose of the player's car
FAR = 260.0                          # nothing is drawn farther than this
CAR_COLORS = [(214, 52, 52), (52, 108, 214), (236, 196, 52), (60, 180, 96), (230, 230, 236),
              (150, 70, 190)]
TEXT, SHADOW, HINT = (250, 250, 250), (10, 10, 20), (190, 200, 220)


class WindowClosed(Exception):
    """Raised when the user closes the game window (or presses ESC) while watching an agent."""


@dataclass
class Hud:
    """Everything drawn on top of the world."""

    score: int = 0
    best: Optional[int] = None
    title: str = ""
    subtitle: str = ""
    info: str = ""


def _lerp(a, b, t: float):
    t = min(max(t, 0.0), 1.0)
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))


def _mix(color: Color, fog: Color, amount: float) -> Color:
    return _lerp(color, fog, amount)


class Renderer:
    """Draws a RaceWorld + HUD into a pygame window."""

    def __init__(self, scale: float = 2.0, caption: str = "Pixel Racer"):
        pygame.init()
        self.scale = float(scale)
        self.window = pygame.display.set_mode((int(W * self.scale), int(H * self.scale)))
        pygame.display.set_caption(caption)
        self.canvas = pygame.Surface((W, H))
        self.clock = pygame.time.Clock()
        self.frame = 0
        self.font = pygame.font.SysFont("consolas,dejavusansmono,couriernew,monospace", 13, bold=True)
        self.font_big = pygame.font.SysFont("consolas,dejavusansmono,couriernew,monospace", 26, bold=True)
        rng = random.Random(11)
        self.stars = [(rng.randrange(W), rng.randrange(HORIZON - 4), rng.uniform(0, 6.28)) for _ in range(70)]
        self.ridge = [[rng.uniform(0.2, 1.0) for _ in range(40)] for _ in range(2)]
        self.light, self.visibility, self.snow_amount = 1.0, 1.0, 0.0
        self.bg_scroll = 0.0
        self.snow: List[list] = [[rng.uniform(0, W), rng.uniform(0, H), rng.uniform(-6, 6),
                                  rng.uniform(40, 90)] for _ in range(90)]
        self.sprite_cache: Dict[tuple, pygame.Surface] = {}
        self.cone = self._make_cone()
        self.debris: List[list] = []
        self._last_crashes = 0
        self._last_frames = 0

    # ------------------------------------------------------------------ public
    def draw(self, world: RaceWorld, hud: Hud) -> None:
        if world.frames < self._last_frames:                        # a new race started
            self.debris.clear()
            self._last_crashes = 0
            self.light, self.visibility = world.weather.light, world.weather.visibility
        self._last_frames = world.frames
        weather = world.weather
        self.light += (weather.light - self.light) * 0.03            # lighting changes slowly
        self.visibility += (weather.visibility - self.visibility) * 0.03
        self.snow_amount += ((1.0 if "snow" in weather.name else 0.0) - self.snow_amount) * 0.03
        fog = _lerp((200, 205, 215), (14, 16, 30), 1.0 - self.light)  # the colour far things fade to
        if "dusk" in weather.name or "dawn" in weather.name:
            fog = _lerp(fog, (230, 140, 100), 0.5)
        c = self.canvas
        self._draw_sky(fog, weather.name)
        self._draw_mountains(world, fog)
        drawables = self._draw_road(world, fog)
        self._draw_objects(world, fog, drawables)
        self._draw_player(world)
        self._draw_snow(world)
        self._draw_darkness(world)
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

    # --------------------------------------------------------------------- sky
    def _draw_sky(self, fog: Color, name: str) -> None:
        light = self.light
        top = _lerp((6, 8, 26), (70, 140, 226), light)
        bottom = _lerp((18, 22, 56), (176, 216, 250), light)
        if "dusk" in name or "dawn" in name:
            bottom = _lerp(bottom, (250, 130, 80), 0.75)
        bottom = _mix(bottom, fog, (1.0 - self.visibility) * 0.8)
        bands = 18
        for i in range(bands):
            y0, y1 = HORIZON * i // bands, HORIZON * (i + 1) // bands + 1
            self.canvas.fill(_lerp(top, bottom, i / (bands - 1)), (0, y0, W, y1 - y0))
        if self.light < 0.6:
            for x, y, phase in self.stars:
                v = int(255 * (0.6 - self.light) / 0.6 * (0.6 + 0.4 * math.sin(self.frame / 9 + phase)))
                self.canvas.set_at((x, y), (v, v, min(255, v + 20)))
        sun_y = int(HORIZON - 8 - 50 * self.light) if self.light > 0.3 else 24
        if self.light > 0.3:
            pygame.draw.circle(self.canvas, _lerp((255, 160, 90), (255, 244, 190), self.light), (250, sun_y), 9)
        else:
            pygame.draw.circle(self.canvas, (225, 228, 240), (252, 26), 7)
            pygame.draw.circle(self.canvas, top, (256, 24), 6)

    def _draw_mountains(self, world: RaceWorld, fog: Color) -> None:
        self.bg_scroll += world.curvature(world.s + 40.0) * world.v * 0.02 * S.DT * 60
        base = _lerp((20, 24, 44), (96, 110, 150), self.light)
        for layer, (shade, height, speed) in enumerate(((0.8, 34, 0.5), (1.0, 22, 1.0))):
            color = _mix(tuple(int(v * shade) for v in base), fog, 0.35 + (1.0 - self.visibility) * 0.5)
            offset = self.bg_scroll * speed
            points = [(0, HORIZON)]
            for i in range(0, W + 17, 16):
                idx = int((i + offset) // 16)
                points.append((i, HORIZON - self.ridge[layer][idx % 40] * height))
            points.append((W + 16, HORIZON))
            pygame.draw.polygon(self.canvas, color, points)

    # -------------------------------------------------------------------- road
    def _draw_road(self, world: RaceWorld, fog: Color):
        """Draws the ground; returns {y: (centre_x, depth)} for placing traffic and trees."""
        c = self.canvas
        snow = self.snow_amount
        light = 0.35 + 0.65 * self.light
        grass_a = _lerp((46, 156, 64), (236, 240, 248), snow)
        grass_b = _lerp((38, 140, 56), (222, 228, 240), snow)
        asphalt_a, asphalt_b = (104, 104, 112), (98, 98, 106)
        hill = world.track.hill(world.s + 60.0)
        horizon = HORIZON + int(hill * 3)
        c.fill(_mix(grass_a, fog, 0.0), (0, horizon, W, H - horizon))
        rows = {}
        curve_slope = curve_off = 0.0
        prev_z = K / (H - 1 - HORIZON)
        for y in range(H - 1, HORIZON, -1):
            z = K / (y - HORIZON)
            dz = z - prev_z
            prev_z = z
            curve_slope += world.curvature(world.s + z) * S.CURVE_MAX * dz * 0.7
            curve_off += curve_slope * dz
            if z > FAR:
                break
            yy = y - (HORIZON - horizon) + int(hill * 3 * (1 - 6.0 / max(z, 6.0)))
            cx = W / 2 + (curve_off - world.x) * FOCAL / z
            half = S.ROAD_HALF * FOCAL / z
            band = int((world.s + z) / 8.0) % 2
            fogged = min(1.0, (z / (S.VIEW_RANGE * max(self.visibility, 0.25) * 2.2)) ** 1.6)
            dark = lambda col: tuple(int(v * light) for v in col)    # noqa: E731
            grass = _mix(dark(grass_a if band else grass_b), fog, fogged)
            road = _mix(dark(asphalt_a if band else asphalt_b), fog, fogged)
            rumble = _mix(dark((226, 226, 232) if band else (210, 50, 50)), fog, fogged)
            c.fill(grass, (0, yy, W, 1))
            edge = max(1.0, 0.6 * FOCAL / z)
            c.fill(rumble, (int(cx - half - edge), yy, int(2 * (half + edge)) + 1, 1))
            c.fill(road, (int(cx - half), yy, int(2 * half) + 1, 1))
            if band:                                            # dashed lane lines
                for lane in range(1, S.LANES):
                    lx = cx + (lane - S.LANES / 2.0) * S.LANE_WIDTH * FOCAL / z
                    c.fill(_mix(dark((236, 236, 240)), fog, fogged), (int(lx), yy, max(1, int(0.18 * FOCAL / z)), 1))
            rows[y] = (cx, z)
        return rows

    # ---------------------------------------------------------- cars and trees
    def _car_sprite(self, kind: int, width: int, rear_lights: float) -> pygame.Surface:
        width = max(3, width)
        key = (kind, width, round(rear_lights, 1))
        sprite = self.sprite_cache.get(key)
        if sprite is None:
            w, h = 28, 16
            base = pygame.Surface((w, h), pygame.SRCALPHA)
            color = CAR_COLORS[kind % len(CAR_COLORS)]
            dark = tuple(int(v * 0.6) for v in color)
            pygame.draw.rect(base, (20, 20, 28), (2, h - 4, 6, 4))              # tyres
            pygame.draw.rect(base, (20, 20, 28), (w - 8, h - 4, 6, 4))
            pygame.draw.rect(base, color, (1, 5, w - 2, h - 8), border_radius=2)  # body
            pygame.draw.rect(base, dark, (4, 1, w - 8, 6), border_radius=2)       # cabin
            pygame.draw.rect(base, (150, 200, 236), (6, 2, w - 12, 4))            # rear window
            glow = _lerp((150, 20, 20), (255, 70, 60), rear_lights)
            pygame.draw.rect(base, glow, (2, 7, 5, 3))                            # tail lights
            pygame.draw.rect(base, glow, (w - 7, 7, 5, 3))
            pygame.draw.rect(base, (230, 230, 200), (11, 10, 6, 2))               # number plate
            sprite = pygame.transform.scale(base, (width, max(2, int(width * h / w))))
            if len(self.sprite_cache) > 400:
                self.sprite_cache.clear()
            self.sprite_cache[key] = sprite
        return sprite

    def _draw_objects(self, world: RaceWorld, fog: Color, rows) -> None:
        items = []
        first = int((world.s - 5.0) // 22.0)
        for k in range(first, first + int((FAR + 30) // 22) + 2):
            gap = k * 22.0 - world.s
            if gap + Z_CAMERA < 8.0 or gap > FAR:
                continue
            for side in (-1, 1):
                items.append((gap + Z_CAMERA, "tree" if (k * 3 + side) % 5 else "rock", side, k))
        for car in world.cars:
            gap = car.s - world.s
            if -2.0 < gap <= min(FAR, world.view_range * 1.25):
                items.append((max(gap + Z_CAMERA, 6.0), "car", car, 0))
        items.sort(key=lambda it: -it[0])
        snow = self.snow_amount
        for z, kind, data, k in items:
            y = HORIZON + int(K / z)
            row = rows.get(y)
            if row is None:
                continue
            cx = row[0]
            scale = FOCAL / z
            fogged = min(1.0, (z / (S.VIEW_RANGE * max(self.visibility, 0.25) * 2.2)) ** 1.6)
            if kind == "car":
                width = int(2 * S.CAR_HALF_WIDTH * 1.25 * scale)
                px = int(cx + data.x * scale - width / 2)
                sprite = self._car_sprite(data.kind, width, 1.0 - self.light)
                if fogged > 0.05:
                    sprite = sprite.copy()
                    sprite.fill((255, 255, 255, int(255 * (1.0 - fogged * 0.85))), special_flags=pygame.BLEND_RGBA_MULT)
                self.canvas.blit(sprite, (px, y - sprite.get_height()))
            else:
                ox = cx + data * (S.ROAD_HALF + 2.6 + (k % 3) * 0.6) * scale
                size = max(2, int(2.6 * scale))
                if kind == "tree":
                    trunk = _mix((90, 60, 40), fog, fogged)
                    leaf = _mix(_lerp((24, 110, 50), (240, 244, 250), snow), fog, fogged)
                    pygame.draw.rect(self.canvas, trunk, (int(ox) - max(1, size // 8), y - size // 2, max(1, size // 4), size // 2))
                    pygame.draw.polygon(self.canvas, leaf, [(int(ox) - size // 2, y - size // 2), (int(ox) + size // 2, y - size // 2), (int(ox), y - size)])
                else:
                    pygame.draw.ellipse(self.canvas, _mix((120, 118, 128), fog, fogged), (int(ox) - size // 2, y - size // 2, size, max(2, size // 2)))

    def _draw_player(self, world: RaceWorld) -> None:
        if world.invulnerable > 0 and (self.frame // 3) % 2 == 0 and not world.recover > 0:
            return
        shake = int(2 * math.sin(self.frame * 1.7)) if world.recover > 0 else 0
        lean = 3 * world.steer if world.v > 3 else 0
        sprite = self._car_sprite(0, 44, 0.0)
        x = W // 2 - sprite.get_width() // 2 + lean + shake
        y = H - sprite.get_height() - 4
        if world.recover > 0:                                    # spinning: smoke puffs
            for _ in range(2):
                self.debris.append([W / 2 + random.uniform(-14, 14), y + 6.0, random.uniform(-20, 20),
                                    random.uniform(-40, -10), 0.0, random.uniform(0.3, 0.8)])
        if world.crashes != self._last_crashes:
            self._last_crashes = world.crashes
            for _ in range(24):
                self.debris.append([W / 2, y + 8.0, random.uniform(-90, 90), random.uniform(-110, -20), 0.0,
                                    random.uniform(0.4, 1.0)])
        if not world.done or world.finished:
            self.canvas.blit(sprite, (x, y))
        if world.offroad and world.v > 5:                       # dust
            self.debris.append([W / 2 + random.uniform(-18, 18), H - 8.0, random.uniform(-15, 15),
                                random.uniform(-30, -10), 0.0, 0.4])
        alive = []
        for p in self.debris:
            p[4] += S.DT
            if p[4] > p[5]:
                continue
            p[0] += p[2] * S.DT
            p[1] += p[3] * S.DT
            p[3] += 90 * S.DT
            fade = p[4] / p[5]
            pygame.draw.circle(self.canvas, _lerp((255, 190, 70), (110, 110, 120), fade), (int(p[0]), int(p[1])), 2)
            alive.append(p)
        self.debris = alive[-200:]

    # -------------------------------------------------------- weather overlays
    def _draw_snow(self, world: RaceWorld) -> None:
        if self.snow_amount < 0.05:
            return
        for p in self.snow:
            p[0] = (p[0] + (p[2] - 0.15 * world.v) * S.DT) % W
            p[1] = (p[1] + p[3] * S.DT) % H
            self.canvas.set_at((int(p[0]), int(p[1])), (255, 255, 255))

    def _make_cone(self) -> pygame.Surface:
        cone = pygame.Surface((W, H), pygame.SRCALPHA)
        for i in range(24, 0, -1):
            t = i / 24.0
            alpha = int(255 * (1.0 - t) ** 0.7)
            pygame.draw.ellipse(cone, (0, 0, 0, alpha), (W // 2 - int(150 * t), H - int(190 * t) - 10,
                                                          int(300 * t), int(190 * t) * 2 // 1))
        return cone

    def _draw_darkness(self, world: RaceWorld) -> None:
        dark = (1.0 - self.light)
        if dark > 0.05:
            overlay = pygame.Surface((W, H), pygame.SRCALPHA)
            overlay.fill((4, 6, 22, int(215 * dark)))
            overlay.blit(self.cone, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)
            self.canvas.blit(overlay, (0, 0))
            rows = {}
            for car in world.cars:                              # tail lights shine through the dark
                gap = car.s - world.s
                if 0 < gap <= min(FAR, world.view_range * 1.25):
                    z = gap + Z_CAMERA
                    y = HORIZON + int(K / z)
                    if y < H:
                        cx = W / 2 + (car.x - world.x) * FOCAL / z
                        for dx in (-0.6, 0.6):
                            pygame.draw.circle(self.canvas, (255, 60, 50), (int(cx + dx * FOCAL / z), y - int(0.5 * FOCAL / z)), 1 + int(FOCAL / z > 8))

    # --------------------------------------------------------------------- HUD
    def _text(self, font, text: str, pos, color=TEXT, center: bool = False) -> None:
        label, shadow = font.render(text, True, color), font.render(text, True, SHADOW)
        rect = label.get_rect(center=pos) if center else label.get_rect(topleft=pos)
        self.canvas.blit(shadow, rect.move(1, 1))
        self.canvas.blit(label, rect)

    def _draw_hud(self, world: RaceWorld, hud: Hud) -> None:
        pygame.draw.rect(self.canvas, (14, 16, 30), (0, 0, W, 20))
        pygame.draw.line(self.canvas, (70, 80, 120), (0, 20), (W, 20))
        self._text(self.font, f"DAY {world.stage}/{world.stages}", (6, 3), (255, 220, 120))
        left = max(0, world.quota - world.progress)
        self._text(self.font, f"CARS {left:>2}", (86, 3), (140, 230, 160) if left > 5 else (255, 120, 100))
        self._text(self.font, f"TIME {max(0, int(world.stage_time)):>2}", (150, 3),
                   TEXT if world.stage_time > 10 else (255, 120, 100))
        self._text(self.font, f"{int(world.v * 3.6):>3} km/h", (214, 3))
        self._text(self.font, f"SCORE {hud.score}", (6, H - 16), HINT)
        self._text(self.font, world.weather.name.upper(), (W - 6 - 8 * len(world.weather.name), H - 16), HINT)
        if hud.info:
            self._text(self.font, hud.info, (W // 2 - 4 * len(hud.info), H - 16), HINT)
        if hud.best is not None:
            self._text(self.font, f"BEST {hud.best}", (W - 90, 24), HINT)
        if hud.title:
            shade = pygame.Surface((W, 52), pygame.SRCALPHA)
            shade.fill((0, 0, 0, 130))
            self.canvas.blit(shade, (0, 66))
            self._text(self.font_big, hud.title, (W // 2, 86), center=True)
            if hud.subtitle:
                self._text(self.font, hud.subtitle, (W // 2, 108), HINT, center=True)
