"""Every constant of the game in one place. Units: metres, seconds, m/s."""

DT = 1.0 / 30.0                  # one physics frame (the game runs at 30 fps)
FPS = 30

# ---- the car
MAX_SPEED = 60.0                 # m/s  (216 km/h)
ACCEL = 14.0                     # throttle
BRAKE = 40.0                     # brake
DRAG = 3.0                       # coasting
OFFROAD_SPEED = 20.0             # on the grass the car is slowed down to about this
OFFROAD_DRAG = 25.0
LAT_SPEED = 8.0                  # sideways speed at full lock (needs speed >= STEER_FULL_SPEED)
STEER_FULL_SPEED = 12.0
CAR_LENGTH = 4.0
CAR_HALF_WIDTH = 0.9

# ---- the road
LANES = 4
LANE_WIDTH = 3.0
ROAD_HALF = LANES * LANE_WIDTH / 2.0         # 6.0: road edge
WALL = ROAD_HALF + 2.8                       # beyond the grass shoulder there are trees / rocks
CURVE_MAX = 1.0 / 220.0                      # sharpest bend (1 / radius in m), at full difficulty
DRIFT_LENGTH = 25.0                          # how hard a bend pushes the car outwards
SEGMENT_MIN, SEGMENT_MAX = 150.0, 400.0      # length of a straight / bend
TRANSITION = 60.0                            # smooth change between two segments

# ---- crashes
RECOVER_TIME = 1.2               # s: spinning, weak steering, no throttle
INVULNERABLE_TIME = 1.8          # s after a crash during which nothing can be hit
CRASH_SPEED_FACTOR = 0.25        # speed left after a crash (of min(own, other car's))

# ---- traffic
SPAWN_FAR = 320.0                # cars are created this far ahead
CULL_BEHIND = 40.0               # and removed this far behind
VIEW_RANGE = 120.0               # how far a driver sees in clear weather (m)
TRAFFIC_SPEED = (0.25, 0.50)     # stage 1: fraction of MAX_SPEED
TRAFFIC_SPEED_LAST = (0.30, 0.66)  # at the last stage
SPACING_FIRST, SPACING_LAST = 130.0, 62.0    # mean distance between cars (m)

# ---- stages ("days")
DEFAULT_STAGES = 8
STAGE_TIME = 60.0                # seconds per stage
QUOTA_FIRST, QUOTA_STEP = 15, 4  # cars to overtake: 15, 19, 23 ...

# name, visibility (of VIEW_RANGE), light (1 = bright day, 0 = black night), grip
WEATHER_PLAN = (
    ("clear day", 1.00, 1.00, 1.00),
    ("clear day", 1.00, 1.00, 1.00),
    ("fog", 0.55, 0.90, 1.00),
    ("dusk", 0.85, 0.55, 1.00),
    ("night", 0.60, 0.20, 1.00),
    ("snow", 0.70, 0.85, 0.70),
    ("foggy night", 0.40, 0.20, 1.00),
    ("misty dawn", 0.50, 0.60, 0.90),
)

# ---- drawing
PIXELS = (320, 240)              # internal resolution, scaled up
HORIZON_Y = 92
