"""Constants of the Breakout game (all sizes in logical pixels; one physics step = 1/60 s)."""
W, H = 480, 600                  # playing field
BRICK_COLS, BRICK_ROWS = 12, 8
BRICK_W, BRICK_H = W // BRICK_COLS, 20
BRICK_TOP = 90                   # y of the first brick row
BRICK_BOTTOM = BRICK_TOP + BRICK_ROWS * BRICK_H
ROW_POINTS = (7, 7, 5, 5, 3, 3, 1, 1)       # from the top row down (as in the Atari original)
WALL_POINTS = sum(ROW_POINTS) * BRICK_COLS  # 384
BRICKS = BRICK_COLS * BRICK_ROWS            # 96

PADDLE_W, PADDLE_H = 84, 14
PADDLE_SMALL = 56                # the paddle shrinks when the ball first touches the ceiling
PADDLE_Y = 556                   # top edge of the paddle
PADDLE_SPEED = 9.0               # per physics step
BALL_R = 6.0
MAX_ANGLE_DEG = 58.0             # ball angle at the very edge of the paddle (from vertical)

SPEED_BASE = 6.0
SPEED_STEP = 0.5                 # faster after every SPEED_EVERY paddle hits
SPEED_EVERY = 6
SPEED_MAX = 11.0
SPEED_BOOST = 1.0                # extra speed after the first brick of the upper four rows
BOOST_ROWS = 4
LIVES = 3
SERVE_STEPS = 30                 # the ball rests on the paddle for half a second
FRAME_SKIP = 2                   # physics steps per agent decision (the paddle moves 18 px per decision)
