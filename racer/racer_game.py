"""
Pixel-art pseudo-3D highway racer (engine + software renderer).

Pure numpy: the frame is a (210, 160, 3) uint8 array, so it can be rendered
headless (for RL / screenshots) and displayed with pygame (see racer_play.py).

Layout of the 160x210 frame
  x   0..7    black margin (left blanking bar)
  y   0..151  playfield (sky rows 0..47, horizon at row 48, ground below)
  y 152..209  black, with the dashboard panel in the middle
Pixels are meant to be shown twice as wide as tall (scale x6, y3).

Game rules
  * 9 discrete actions: NOOP, GAS, RIGHT, LEFT, BRAKE, BRAKE+RIGHT,
    BRAKE+LEFT, RIGHT+GAS, LEFT+GAS
  * a crash drops the speed (it is NOT game over)
  * every day you must overtake a quota of cars (200 on day 1, 300 after);
    cars that overtake you add to the quota again
  * a day lasts one full cycle: day -> dusk -> night -> dawn
  * from day 2 a day may bring fog (cars reduced to tail lights, short
    view) or snow (low traction)
  * game over when a day ends and the quota is not reached
"""
import numpy as np

# ----------------------------------------------------------------- geometry
W, H = 160, 210
LEFT_MARGIN = 8
PLAY_H = 152
HORIZON = 48
YB = 147                    # base row of the player's car
HW0 = 49.5                  # half road width (px) at row YB
CX0 = 85.0                  # screen x of the road centre when p_cam == 0
D_PERSP = 30.0
ROW_K = 0.015               # road bend strength (px per row^2)
ZSPAWN = 430.0
ZREMOVE = 700.0
ZCOLLIDE = 3.6              # half depth of a car for collisions
LANES = np.array([-0.62, -0.21, 0.21, 0.62])
CAR_HALF_W = 0.15           # in road half-widths

VMAX = 100.0
ACC = 0.42
COAST = 0.10
BRAKE = 1.1
ZS = 0.1                    # world units per tick per speed unit
ODO_K = 0.0034
STEER = 0.034
PUSH = 0.016

DAY_TICKS = 4800            # 30 ticks = 1 s  ->  160 s per day
QUOTA_FIRST = 200
QUOTA_NEXT = 300

ACTIONS = ["NOOP", "GAS", "RIGHT", "LEFT", "BRAKE", "BRAKE+RIGHT",
           "BRAKE+LEFT", "RIGHT+GAS", "LEFT+GAS"]
_STEER = [0, 0, 1, -1, 0, 1, -1, 1, -1]
_GAS = [0, 1, 0, 0, 0, 0, 0, 1, 1]
_BRAKE = [0, 0, 0, 0, 1, 1, 1, 0, 0]

# ------------------------------------------------------------------ palette
# (phase, sky, ground, hills)
_KEYS = [
    (0.00, (14, 26, 110), (0, 74, 0), (166, 136, 12)),
    (0.40, (14, 26, 110), (0, 74, 0), (166, 136, 12)),
    (0.47, (176, 64, 24), (0, 44, 0), (120, 72, 10)),
    (0.54, (44, 44, 44), (0, 10, 0), (80, 80, 80)),
    (0.60, (38, 38, 38), (0, 0, 0), (104, 104, 104)),
    (0.84, (38, 38, 38), (0, 0, 0), (104, 104, 104)),
    (0.90, (80, 80, 84), (60, 60, 66), (116, 116, 120)),
    (0.96, (40, 60, 120), (0, 50, 10), (150, 125, 14)),
    (1.00, (14, 26, 110), (0, 74, 0), (166, 136, 12)),
]
FOG = (80, 80, 84)
SNOW_GROUND = (222, 226, 232)
SNOW_SKY = (124, 128, 146)
SNOW_HILL = (196, 200, 208)
WHITE = (236, 236, 236)
BLACK = (0, 0, 0)

HILL_L = [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 6, 5, 5, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1, 1]
HILL_R = [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 5, 5, 5, 4, 4, 4, 5, 5, 5, 4, 3, 3, 2, 2, 1, 1]

CAR_COLORS = [(62, 112, 200), (176, 176, 176), (190, 60, 52), (210, 170, 40),
              (60, 150, 80)]
LIGHT_COLOR = (214, 72, 192)
PLAYER_COLOR = (200, 200, 200)

# ---------------------------------------------------------------- sprites
def _build_car_mask():
    m = np.zeros((12, 16), dtype=bool)
    m[:, 4:12] = True                    # body
    m[0, 4:6] = False
    m[0, 10:12] = False                  # rounded rear corners
    for r in (1, 3, 5, 7, 9, 11):        # wheel / wing stripes
        m[r, 0:4] = True
        m[r, 12:16] = True
    return m


CAR_MASK = _build_car_mask()

_DIGITS = {
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "001", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
}
_ROWMAP = [0, 1, 1, 2, 3, 3, 4]
DIGIT_MASKS = {}
for _k, _rows in _DIGITS.items():
    _m = np.zeros((7, 6), dtype=bool)
    for _r in range(7):
        for _c in range(3):
            if _rows[_ROWMAP[_r]][_c] == "1":
                _m[_r, _c * 2:_c * 2 + 2] = True
    DIGIT_MASKS[_k] = _m

ICON_CAR = np.array([
    [0, 1, 1, 1, 1, 0],
    [1, 1, 1, 1, 1, 1],
    [0, 1, 1, 1, 1, 0],
    [1, 1, 1, 1, 1, 1],
    [1, 0, 1, 1, 0, 1],
    [1, 0, 0, 0, 0, 1]], dtype=bool)
ICON_FLAG = np.array([
    [1, 1, 0, 0, 1, 1, 0, 0],
    [1, 1, 0, 0, 1, 1, 0, 0],
    [0, 0, 1, 1, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 1],
    [1, 1, 0, 0, 1, 1, 0, 0],
    [1, 1, 0, 0, 1, 1, 0, 0]], dtype=bool)

HUD_STYLES = [
    dict(panel=(112, 22, 42), box=(198, 122, 84), digit=(0, 0, 0),
         tenth_bg=(0, 0, 0), tenth_fg=(198, 122, 84),
         day_bg=(198, 122, 84), day_fg=(0, 0, 0),
         cnt_bg=(198, 122, 84), cnt_fg=(0, 0, 0)),
    dict(panel=(176, 40, 30), box=(228, 160, 62), digit=(0, 0, 0),
         tenth_bg=(0, 0, 0), tenth_fg=(228, 160, 62),
         day_bg=(60, 168, 90), day_fg=(0, 0, 0),
         cnt_bg=(0, 0, 0), cnt_fg=(70, 190, 90)),
]


def _lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def _quant(c, q=4):
    return tuple(int(round(v / q) * q) for v in np.clip(c, 0, 255))


class RacerGame:
    def __init__(self, seed=None):
        self.reset(seed)

    # ------------------------------------------------------------- reset
    def reset(self, seed=None, day_tick=0, weather="clear"):
        self.rng = np.random.default_rng(seed)
        self.tick = 0
        self.day = 1
        self.day_tick = day_tick
        self.p = 0.0
        self.pv = 0.0
        self.speed = 0.0
        self.odo = 0.0
        self.pz = 0.0
        self.quota = QUOTA_FIRST
        self.quota_max = QUOTA_FIRST
        self.quota_met = False
        self.crash_t = 0
        self.cars = []
        self.spawn_timer = 20
        self.game_over = False
        self.hill_scroll = 0.0
        self.weather = weather
        self.wx0, self.wx1 = 0.0, 0.0
        if weather != "clear":
            self.wx0, self.wx1 = 0.0, 0.46
        self.total_passed = 0
        self._kx = [-600.0, 0.0]
        self._kv = [0.0, 0.0]
        self._kend = 0.0
        self._ensure_track(4000.0)
        self._zrows = np.array([D_PERSP * ((YB - HORIZON) / (y - HORIZON) - 1.0)
                                for y in range(HORIZON + 1, PLAY_H)])
        # pre-roll a few cars so the screen is not empty at the start
        for _ in range(7):
            self._spawn(initial=True)
        return self

    # ------------------------------------------------------------- track
    def _ensure_track(self, upto):
        while self._kend < upto:
            v_prev = self._kv[-1]
            length = self.rng.uniform(350, 1500)
            v_new = float(self.rng.choice(
                [0, 0, 0.3, -0.3, 0.5, -0.5, 0.7, -0.7, 0.9, -0.9]))
            self._kx.append(self._kend + length)
            self._kv.append(v_prev)
            self._kx.append(self._kend + length + 90)
            self._kv.append(v_new)
            self._kend += length + 90
        self._kxa = np.array(self._kx)
        self._kva = np.array(self._kv)

    def curve_at(self, x):
        return np.interp(x, self._kxa, self._kva)

    # ----------------------------------------------------------- phases
    @property
    def phase(self):
        return self.day_tick / DAY_TICKS

    def _weather_amount(self):
        if self.weather == "clear":
            return 0.0
        f = self.phase
        fade = 0.03
        a = np.clip((f - self.wx0) / fade, 0, 1) * np.clip((self.wx1 - f) / fade, 0, 1)
        return float(a)

    def palette(self):
        f = self.phase
        for i in range(len(_KEYS) - 1):
            f0, s0, g0, h0 = _KEYS[i]
            f1, s1, g1, h1 = _KEYS[i + 1]
            if f0 <= f <= f1:
                t = (f - f0) / (f1 - f0)
                sky, gr, hill = _lerp(s0, s1, t), _lerp(g0, g1, t), _lerp(h0, h1, t)
                break
        wa = self._weather_amount()
        hill_vis = True
        if self.weather == "fog" and wa > 0:
            sky, gr = _lerp(sky, FOG, wa), _lerp(gr, FOG, wa)
            hill = _lerp(hill, FOG, wa)
            hill_vis = wa < 0.6
        elif self.weather == "snow" and wa > 0:
            sky, gr = _lerp(sky, SNOW_SKY, wa), _lerp(gr, SNOW_GROUND, wa)
            hill = _lerp(hill, SNOW_HILL, wa)
        night = 0.52 <= f <= 0.88
        lights_only = night or (self.weather == "fog" and wa > 0.4)
        vis = 49.0
        if f < 0.46:
            vis = 49.0
        elif f < 0.54:
            vis = 49 + (f - 0.46) / 0.08 * 30
        elif f < 0.84:
            vis = 79.0
        elif f < 0.92:
            vis = 79 - (f - 0.84) / 0.08 * 25
        else:
            vis = 54.0
        if self.weather == "fog":
            vis = max(vis, 49 + wa * 46)
        snow = self.weather == "snow" and wa > 0.5
        return dict(sky=_quant(sky), ground=_quant(gr), hill=_quant(hill),
                    hill_vis=hill_vis, lights_only=lights_only,
                    vis_row=int(vis), snow=snow, fog=self.weather == "fog" and wa > 0.4)

    # ------------------------------------------------------------- cars
    def _spawn(self, initial=False):
        for _ in range(6):
            v_c = float(self.rng.uniform(32, 72))
            lane = float(self.rng.choice(LANES))
            if initial:
                z = float(self.rng.uniform(40, 420))
            elif v_c <= self.speed + 2:
                z = ZSPAWN + float(self.rng.uniform(0, 60))
            else:
                z = -float(self.rng.uniform(90, 260))
                if abs(lane - self.p) < 0.35:
                    continue
            if any(abs(c["z"] - z) < 110 and abs(c["l"] - lane) < 0.3 for c in self.cars):
                continue
            self.cars.append(dict(
                z=z, l=lane, lt=lane, v=v_c,
                color=CAR_COLORS[int(self.rng.integers(len(CAR_COLORS)))],
                s=1 if z > 0 else -1, cool=0))
            return

    # ------------------------------------------------------------- step
    def step(self, action):
        ev = dict(passed=0, overtaken=0, crashed=False, quota_met=False,
                  day_complete=False, game_over=False)
        if self.game_over:
            ev["game_over"] = True
            return ev
        pal = self.palette()
        steer, gas, brake = _STEER[action], _GAS[action], _BRAKE[action]

        # --- speed
        accf = 0.35 if self.crash_t > 0 else 1.0
        if self.crash_t > 0:
            self.crash_t -= 1
        if gas:
            self.speed += ACC * accf
        elif brake:
            self.speed -= BRAKE
        else:
            self.speed -= COAST
        if abs(self.p) > 1.02:
            self.speed -= 0.6
        self.speed = float(np.clip(self.speed, 0.0, VMAX))

        # --- steering (+ centrifugal push, inertia on snow)
        eff = 0.35 + 0.65 * min(1.0, self.speed / 35.0)
        target = steer * STEER * eff
        if pal["snow"]:
            self.pv += 0.15 * (target - self.pv)
        else:
            self.pv = target
        c_near = float(self.curve_at(self.pz + 25.0))
        push = -c_near * (self.speed / VMAX) ** 2 * PUSH
        self.p = float(np.clip(self.p + self.pv + push, -1.3, 1.3))

        # --- progress
        dz = self.speed * ZS
        self.pz += dz
        self.odo += self.speed * ODO_K
        self._ensure_track(self.pz + 4000.0)
        c_far = float(self.curve_at(self.pz + 500.0))
        self.hill_scroll -= c_far * self.speed * 0.0035

        # --- other cars
        for c in self.cars:
            c["z"] += (c["v"] - self.speed) * ZS
            if c["cool"] > 0:
                c["cool"] -= 1
            if self.rng.random() < 0.0015 and abs(c["l"] - c["lt"]) < 0.01:
                i = int(np.argmin(np.abs(LANES - c["lt"])))
                i = int(np.clip(i + self.rng.choice([-1, 1]), 0, len(LANES) - 1))
                c["lt"] = float(LANES[i])
            c["l"] += float(np.clip(c["lt"] - c["l"], -0.012, 0.012))
            if -60 < c["z"] < 0 and abs(c["l"] - self.p) < 0.34:
                c["l"] += 0.02 * (1 if c["l"] >= self.p else -1)
                c["lt"] = c["l"]
            ns = 1 if c["z"] > 0 else -1
            if c["s"] > 0 and ns < 0:
                ev["passed"] += 1
                self.total_passed += 1
                if self.quota > 0:
                    self.quota -= 1
            elif c["s"] < 0 and ns > 0:
                ev["overtaken"] += 1
                if self.quota > 0 and not self.quota_met:
                    self.quota = min(self.quota + 1, self.quota_max)
            c["s"] = ns
            # collision
            if (not ev["crashed"] and c["cool"] == 0 and abs(c["z"]) < ZCOLLIDE
                    and abs(c["l"] - self.p) < 2 * CAR_HALF_W):
                ev["crashed"] = True
                self.speed = min(self.speed, 22.0)
                self.crash_t = 24
                c["cool"] = 45
                side = 1 if self.p >= c["l"] else -1
                self.p = float(np.clip(self.p + 0.12 * side, -1.3, 1.3))
                c["l"] -= 0.08 * side
        self.cars = [c for c in self.cars if -350 < c["z"] < ZREMOVE]
        self.spawn_timer -= 1
        if self.spawn_timer <= 0:
            self._spawn()
            self.spawn_timer = max(4, int(self.rng.exponential(13 - min(self.day, 6) * 0.7)))

        # --- quota / day cycle
        if self.quota <= 0 and not self.quota_met:
            self.quota_met = True
            ev["quota_met"] = True
        self.tick += 1
        self.day_tick += 1
        if self.day_tick >= DAY_TICKS:
            if self.quota > 0:
                self.game_over = True
                ev["game_over"] = True
            else:
                self.day += 1
                self.day_tick = 0
                self.quota = self.quota_max = QUOTA_NEXT
                self.quota_met = False
                ev["day_complete"] = True
                r = self.rng.random()
                self.weather = "clear" if r < 0.4 else ("fog" if r < 0.7 else "snow")
                self.wx0 = float(self.rng.uniform(0.02, 0.16))
                self.wx1 = min(0.46, self.wx0 + float(self.rng.uniform(0.2, 0.3)))
        return ev

    # ----------------------------------------------------- road geometry
    def road_geometry(self):
        """Returns (rows, centre_x, half_width) for rows HORIZON+1..PLAY_H-1."""
        rows = np.arange(HORIZON + 1, PLAY_H)
        zr = np.clip(self._zrows, 0, None)
        c_rows = self.curve_at(self.pz + zr)
        # accumulate from the bottom row (YB) upwards
        idx = np.arange(YB, HORIZON, -1)            # rows YB .. 49
        c_up = c_rows[idx - (HORIZON + 1)]
        ddx = np.cumsum(c_up * ROW_K)
        off_up = np.cumsum(ddx)
        off = np.zeros(len(rows))
        off[idx - (HORIZON + 1)] = off_up
        hw = HW0 * (rows - HORIZON) / (YB - HORIZON)
        p_cam = 0.78 * self.p
        cx = CX0 + off - p_cam * hw
        return rows, cx, hw, off

    # ----------------------------------------------------------- render
    def render(self):
        fb = np.zeros((H, W, 3), dtype=np.uint8)
        pal = self.palette()
        rows, cx, hw, off = self.road_geometry()

        fb[0:HORIZON, LEFT_MARGIN:] = pal["sky"]
        fb[HORIZON:PLAY_H, LEFT_MARGIN:] = pal["ground"]

        if pal["hill_vis"]:
            for base, prof in ((47, HILL_L), (133, HILL_R)):
                x0 = int(round(base - len(prof) / 2 + self.hill_scroll)) % 200 - 20
                for i, h in enumerate(prof):
                    x = x0 + i
                    if LEFT_MARGIN <= x < W:
                        fb[HORIZON - h:HORIZON, x] = pal["hill"]

        vis = pal["vis_row"]
        snow = pal["snow"] or (self.weather == "snow" and self._weather_amount() > 0.3)
        prev_l = prev_r = None
        for k, y in enumerate(rows):
            if y < vis:
                prev_l = prev_r = None
                continue
            col = self._line_color(y, snow)
            xl, xr = int(round(cx[k] - hw[k])), int(round(cx[k] + hw[k]))
            wid = 2 if y >= 112 else 1
            for x, prev, name in ((xl, prev_l, "l"), (xr, prev_r, "r")):
                lo = hi = x
                if prev is not None and abs(x - prev) > 1:
                    lo, hi = min(x, prev + (1 if x > prev else -1)), max(x, prev + (1 if x > prev else -1))
                for xx in range(lo, hi + wid):
                    if LEFT_MARGIN <= xx < W:
                        fb[y, xx] = col
            prev_l, prev_r = xl, xr

        # --- cars far -> near
        drawables = []
        for c in self.cars:
            if c["z"] < -D_PERSP * 0.55 or c["z"] > ZREMOVE:
                continue
            yb = HORIZON + (YB - HORIZON) * D_PERSP / (D_PERSP + c["z"])
            drawables.append((c["z"], yb, c))
        drawables.sort(key=lambda t: -t[0])
        for z, yb, c in drawables:
            yb_i = int(round(yb))
            if yb_i < max(vis, HORIZON + 1):
                continue
            k = int(np.clip(yb_i, HORIZON + 1, PLAY_H - 1)) - (HORIZON + 1)
            s = min(1.0, (yb - HORIZON) / (YB - HORIZON))
            xc = cx[k] + c["l"] * hw[k]      # road centre already includes the camera shift
            col = tuple(int(v * 0.5) for v in c["color"]) if snow else c["color"]
            self._draw_car(fb, xc, yb_i, s, col, pal["lights_only"])

        # --- player
        shake = 0
        if self.crash_t > 0:
            shake = 1 if (self.crash_t // 2) % 2 else -1
        px = cx[YB - (HORIZON + 1)] + self.p * hw[YB - (HORIZON + 1)] + shake
        self._draw_car(fb, px, YB, 1.0, (70, 72, 84) if snow else PLAYER_COLOR, False)

        # --- left margin + below playfield
        fb[0:PLAY_H, 0:LEFT_MARGIN] = 0
        fb[PLAY_H:, :] = 0
        self._draw_hud(fb)
        return fb

    # ---------------------------------------------------------- helpers
    def _line_color(self, y, snow):
        if snow:
            if y >= 135: return (60, 60, 72)
            if y >= 115: return (88, 88, 100)
            if y >= 95: return (116, 116, 128)
            if y >= 75: return (144, 146, 158)
            return (170, 172, 184)
        if y >= 135: return WHITE
        if y >= 115: return (200, 200, 200)
        if y >= 95: return (160, 160, 160)
        if y >= 75: return (116, 116, 116)
        if y >= 60: return (82, 82, 82)
        return (58, 58, 58)

    def _draw_car(self, fb, xc, yb, s, color, lights):
        w = max(2, int(round(16 * s)))
        h = max(1, int(round(12 * s)))
        if lights:
            wd = max(1, int(round(w * 0.22)))
            sp = max(2, int(round(w * 0.62)))
            ht = 1 if h < 7 else 2
            xl = int(round(xc - sp / 2 - wd / 2))
            for xx0 in (xl, xl + sp):
                self._rect(fb, xx0, yb - ht + 1, xx0 + wd, yb + 1, LIGHT_COLOR)
            return
        iy = (np.arange(h) * 12) // h
        ix = (np.arange(w) * 16) // w
        mask = CAR_MASK[iy][:, ix]
        x0 = int(round(xc - w / 2))
        y0 = yb - h + 1
        for r in range(h):
            yy = y0 + r
            if yy < 0 or yy >= PLAY_H:
                continue
            xs = np.nonzero(mask[r])[0] + x0
            xs = xs[(xs >= LEFT_MARGIN) & (xs < W)]
            fb[yy, xs] = color

    @staticmethod
    def _rect(fb, x0, y0, x1, y1, color):
        x0, x1 = max(x0, 0), min(x1, W)
        y0, y1 = max(y0, 0), min(y1, H)
        if x1 > x0 and y1 > y0:
            fb[y0:y1, x0:x1] = color

    def _blit_mask(self, fb, mask, x, y, color):
        h, w = mask.shape
        ys, xs = np.nonzero(mask)
        ys, xs = ys + y, xs + x
        ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
        fb[ys[ok], xs[ok]] = color

    def _text(self, fb, s, x, y, color, pitch=8):
        for i, ch in enumerate(s):
            if ch in DIGIT_MASKS:
                self._blit_mask(fb, DIGIT_MASKS[ch], x + i * pitch, y, color)

    def _draw_hud(self, fb):
        st = HUD_STYLES[(self.day - 1) % 2]
        self._rect(fb, 48, 158, 112, 189, st["panel"])
        # odometer
        self._rect(fb, 56, 161, 96, 170, st["box"])
        self._rect(fb, 96, 161, 104, 170, st["tenth_bg"])
        odo = int(self.odo)
        self._text(fb, "%04d" % (odo % 10000), 59, 162, st["digit"], pitch=8)
        self._text(fb, str(int(self.odo * 10) % 10), 97, 162, st["tenth_fg"])
        # day number
        self._rect(fb, 57, 176, 65, 185, st["day_bg"])
        self._text(fb, str((self.day) % 10), 58, 177, st["day_fg"])
        # cars left / flag
        self._rect(fb, 72, 176, 104, 185, st["cnt_bg"])
        if self.quota <= 0:
            self._blit_mask(fb, ICON_FLAG, 73, 178, st["cnt_fg"])
            self._blit_mask(fb, ICON_FLAG, 83, 178, st["cnt_fg"])
        else:
            self._blit_mask(fb, ICON_CAR, 73, 178, st["cnt_fg"])
            self._text(fb, "%03d" % self.quota, 82, 177, st["cnt_fg"], pitch=7)

    # --------------------------------------------------------- features
    def observe(self, n_cars=6):
        """Compact feature vector for RL (respects night / fog visibility)."""
        pal = self.palette()
        vis = pal["vis_row"]
        f = [self.p, self.speed / VMAX, self.pv * 20.0, self.crash_t / 24.0]
        for dz in (20, 80, 200, 400, 800):
            f.append(float(self.curve_at(self.pz + dz)))
        vis_cars = []
        for c in self.cars:
            if -40 < c["z"] < 500:
                yb = HORIZON + (YB - HORIZON) * D_PERSP / (D_PERSP + max(c["z"], 0))
                if yb >= vis:
                    vis_cars.append(c)
        vis_cars.sort(key=lambda c: abs(c["z"]))
        for i in range(n_cars):
            if i < len(vis_cars):
                c = vis_cars[i]
                f += [1.0, c["z"] / 300.0, c["l"] - self.p, (c["v"] - self.speed) / 50.0]
            else:
                f += [0.0, 2.0, 0.0, 0.0]
        f += [self.quota / max(1, self.quota_max), self.phase,
              (vis - 49) / 50.0, 1.0 if pal["snow"] else 0.0]
        return np.array(f, dtype=np.float32)
