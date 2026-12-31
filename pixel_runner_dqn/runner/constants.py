"""Numeric constants shared by the game core, the renderer and the RL environment."""

# --- screen -----------------------------------------------------------------
WIDTH = 600
HEIGHT = 150
SCALE = 2               # default window scale (window = 1200 x 300)
FPS = 60
GROUND = 127            # y of the ground line (feet / obstacle bottoms)
PLAYER_X = 30           # the runner never moves horizontally

# --- colours ----------------------------------------------------------------
DAY_FG = (60, 60, 60)
DAY_BG = (247, 247, 247)
CLOUD_COLOR = (200, 200, 200)
HINT_COLOR = (140, 140, 140)

# --- physics ----------------------------------------------------------------
JUMP_VELOCITY = -10.5
GRAVITY = 0.6
FAST_FALL = 1.2         # extra gravity while the duck key is held in mid-air
START_SPEED = 6.0
MAX_SPEED = 13.0
ACCELERATION = 0.0015   # speed gained per frame
SCORE_FACTOR = 0.04     # score gained per frame = speed * SCORE_FACTOR

# --- obstacle spawning ------------------------------------------------------
SPAWN_X = WIDTH + 20
DESPAWN_X = -60
DRONE_MIN_SCORE = 300
DRONE_PROBABILITY = 0.25
DRONE_HEIGHTS = (GROUND - 4, GROUND - 28, GROUND - 48)
GAP_MIN_BASE, GAP_MIN_PER_SPEED = 180, 12
GAP_MAX_BASE, GAP_MAX_PER_SPEED = 320, 18
