class Cloud:
    """A decorative cloud drifting slowly to the left."""

    PARALLAX = 0.3      # clouds move slower than the ground

    def __init__(self, x: float, y: int):
        self.x = float(x)
        self.y = y

    def update(self, speed: float) -> None:
        self.x -= speed * self.PARALLAX
