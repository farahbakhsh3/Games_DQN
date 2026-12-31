"""Numbers shared by the game core, the renderer and the RL environment."""

# --- screen -----------------------------------------------------------------
WIDTH = 288
HEIGHT = 512
SCALE = 1                   # default window scale (window = 288 x 512)
FPS = 60
GROUND_Y = 400              # top of the ground strip: touching it kills the bird

# --- bird -------------------------------------------------------------------
BIRD_X = 70                 # horizontal centre; the bird never moves sideways
START_Y = 220.0
START_JITTER = 20.0         # the start height is random within +- this many pixels
BIRD_W, BIRD_H = 30, 24     # sprite size (drawing only)
HIT_W, HIT_H = 18, 12       # collision box, a bit smaller than the sprite

# --- physics (per frame, 60 fps) ---------------------------------------------
GRAVITY = 0.25
FLAP_VELOCITY = -4.6        # a flap SETS the vertical speed (it does not add to it)
MAX_FALL_SPEED = 8.0

# --- pipes ------------------------------------------------------------------
PIPE_WIDTH = 54
PIPE_GAP = 100              # vertical opening
PIPE_SPACING = 170          # distance between the left edges of two consecutive pipes
PIPE_SPEED = 2.0            # constant scroll speed
PIPE_MARGIN = 50            # a gap never gets closer than this to the ceiling / ground
FIRST_PIPE_X = WIDTH + 30
SPAWN_X = WIDTH + 10
DESPAWN_X = -PIPE_WIDTH - 10
GAP_CENTER_MIN = PIPE_MARGIN + PIPE_GAP / 2
GAP_CENTER_MAX = GROUND_Y - PIPE_MARGIN - PIPE_GAP / 2
