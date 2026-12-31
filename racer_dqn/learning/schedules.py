class LinearSchedule:
    """Value that moves linearly from ``start`` to ``end`` over ``duration`` steps.

    ``offset`` is the step at which the schedule starts (non-zero when resuming).
    """

    def __init__(self, start: float, end: float, duration: int, offset: int = 0):
        self.start = float(start)
        self.end = float(end)
        self.duration = max(1, int(duration))
        self.offset = int(offset)

    def __call__(self, step: int) -> float:
        fraction = min(1.0, max(0.0, (step - self.offset) / self.duration))
        return self.start + (self.end - self.start) * fraction
