"""Every constant of the game in one place. Units: world units (u), seconds, radians."""

WIDTH, HEIGHT = 20.0, 14.0           # the world is WIDTH x HEIGHT units; y points up
CEILING = HEIGHT + 4.0               # flying higher than this counts as lost
DT = 1.0 / 50.0                      # one physics frame (the game runs at 50 fps)

GRAVITY = 2.0                        # u / s^2 downwards
MAIN_ACCEL = 5.0                     # u / s^2 along the lander's "up" axis
ROT_ACCEL = 4.0                      # rad / s^2 from a rotation thruster
MAX_ANGVEL = 3.0                     # rad / s

HULL_RADIUS = 0.5                    # the hull is a disc of this radius around the centre
FOOT_X, FOOT_Y = 0.65, -0.7          # the two feet, in the lander's own frame

# terrain: a polyline with one control point per unit of x
POINT_SPACING = 1.0
GROUND_MIN, GROUND_MAX = 0.6, 3.4
PAD_POINTS = 4                       # flat control points -> pad is (PAD_POINTS - 1) units wide
PAD_WIDTH = (PAD_POINTS - 1) * POINT_SPACING

# start of every flight
START_Y = HEIGHT - 1.5
START_X_MARGIN = 3.0
START_VX, START_VY = 1.0, 0.8        # |vx| <= START_VX, vy in [-START_VY, 0]
START_ANGLE, START_ANGVEL = 0.3, 0.3

# a touchdown is a landing only if it is slower / straighter than this and on the pad
MAX_LAND_VY = 1.5
MAX_LAND_VX = 1.0
MAX_LAND_ANGLE = 0.20

FPS = 50
PIXELS_PER_UNIT = 40                 # drawing scale (before --scale)
