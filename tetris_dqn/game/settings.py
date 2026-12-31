"""Constants of the Tetris game."""
ROWS = 20
COLS = 10
ROTATIONS = 4                       # rotation slots in the action space (some pieces have fewer)
ACTIONS = ROTATIONS * COLS          # an action = (rotation, column) where the piece is dropped
PIECE_KINDS = "IOTSZJL"
LINE_SCORE = (0, 100, 300, 500, 800)    # the classic score for 0..4 lines (x level)
LINES_PER_LEVEL = 10
GRAVITY_FRAMES = (48, 43, 38, 33, 28, 23, 18, 13, 8, 6, 5, 4, 3, 2, 1)   # frames per row at 60 fps by level
