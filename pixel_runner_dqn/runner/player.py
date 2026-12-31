from runner.constants import FAST_FALL, GRAVITY, GROUND, JUMP_VELOCITY, PLAYER_X
from runner.hitbox import HitBox
from runner.sprite_data import DUCK_FRAMES, RUN_FRAMES, size_of


class Player:
    """The runner: vertical physics + hit-box. It never moves horizontally."""

    RUN_SIZE = size_of(RUN_FRAMES[0])      # also used while in the air
    DUCK_SIZE = size_of(DUCK_FRAMES[0])
    HITBOX_INSET_X = 4
    HITBOX_INSET_Y = 3

    def __init__(self, x: int = PLAYER_X):
        self.x = x
        self.reset()

    def reset(self) -> None:
        self.y = float(GROUND)      # y of the feet
        self.velocity = 0.0
        self.on_ground = True
        self.ducking = False

    def jump(self) -> bool:
        """Start a jump. Returns True if a jump actually started."""
        if not self.on_ground:
            return False
        self.velocity = JUMP_VELOCITY
        self.on_ground = False
        return True

    def update(self, duck_pressed: bool) -> None:
        """Advance one frame."""
        self.ducking = bool(duck_pressed) and self.on_ground
        if self.on_ground:
            return
        self.velocity += GRAVITY + (FAST_FALL if duck_pressed else 0.0)
        self.y += self.velocity
        if self.y >= GROUND:
            self.y = float(GROUND)
            self.velocity = 0.0
            self.on_ground = True

    @property
    def size(self):
        return self.DUCK_SIZE if self.ducking else self.RUN_SIZE

    def hitbox(self) -> HitBox:
        w, h = self.size
        top = int(self.y) - h
        return HitBox(self.x + self.HITBOX_INSET_X, top + self.HITBOX_INSET_Y,
                      w - 2 * self.HITBOX_INSET_X, h - 2 * self.HITBOX_INSET_Y)
