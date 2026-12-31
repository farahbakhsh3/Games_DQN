"""Constants of the backgammon game (standard rules, no doubling cube)."""
POINTS = 24                   # points on the board (index 0..23 from the mover's point of view)
CHECKERS = 15                 # per side
HOME = range(0, 6)            # the mover's home board (points 1..6)
BAR = 24                      # pseudo-index of the bar (entering checkers)
DICE_SLOTS = 4                # a double gives four moves
SOURCES = POINTS + 1          # 24 points + the bar
DIE_FACES = 6
ACTIONS = SOURCES * DIE_FACES # 150: (source, die) pairs; source BAR = 24
PIP_TOTAL = 167               # pips of a full side at the start (normaliser)
