import random
from dataclasses import dataclass
from typing import List, NamedTuple, Optional

from game import settings as S
from game.action import Action
from game.track import Track


class Weather(NamedTuple):
    name: str
    visibility: float       # fraction of S.VIEW_RANGE a driver can see
    light: float            # 1 = bright day, 0 = black night
    grip: float             # 1 = dry road


def weather_for(stage: int) -> Weather:
    plan = S.WEATHER_PLAN
    index = stage - 1 if stage <= len(plan) else 2 + (stage - 3) % (len(plan) - 2)
    return Weather(*plan[index])


@dataclass
class Car:
    s: float                # distance along the road
    lane: int
    v: float                # speed (m/s)
    kind: int               # colour / model for drawing
    behind: bool = False    # True once the player has overtaken it

    @property
    def x(self) -> float:
        return (self.lane - (S.LANES - 1) / 2.0) * S.LANE_WIDTH


class FrameResult(NamedTuple):
    overtaken: int
    passed_by: int
    crashed: bool
    offroad: bool
    stage_cleared: bool
    done: bool
    finished: bool


class RaceWorld:
    """The rules of the race (no pygame, no learning).

    The player drives along an endless road with ``S.LANES`` lanes and tries to overtake enough
    cars before the time of every stage ("day") runs out. A crash does not end the race: the car
    loses most of its speed, spins for a moment and is invulnerable for a short while. Cars that
    pass you cost you a point, so being slow is punished. Every stage has more cars, faster
    traffic, sharper bends, a bigger quota and its own weather (fog, dusk, night, snow ...).
    The race ends when the time of a stage is up (game over) or the last stage is cleared.
    """

    def __init__(self, seed: Optional[int] = None, stages: int = S.DEFAULT_STAGES,
                 start_stage: int = 1):
        self.stages = max(1, int(stages))
        self.rng = random.Random(seed)
        self.track = Track(0)
        self.reset(seed, start_stage)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: Optional[int] = None, start_stage: int = 1) -> None:
        if seed is not None:
            self.rng = random.Random(seed)
        self.track = Track(self.rng.randrange(1 << 30))
        self.s = 0.0                    # distance driven
        self.x = 0.0                    # lateral position (m, 0 = road centre, + = right)
        self.v = 0.0
        self.steer = 0                  # last steering command (for drawing)
        self.stage = min(max(1, int(start_stage)), self.stages)
        self.stage_time = S.STAGE_TIME
        self.progress = 0               # net cars overtaken in this stage
        self.score = 0                  # net cars overtaken in the whole race
        self.overtakes = self.passed_by = self.crashes = 0
        self.recover = 0.0              # seconds left of spinning after a crash
        self.invulnerable = 0.0
        self.offroad = False
        self.frames = 0
        self.outcome = ""               # "", "game over" or "finished"
        self.cars: List[Car] = []
        self._cursor = 60.0             # how far ahead cars have been created
        self._fill_traffic()

    # ----------------------------------------------------------- stage helpers
    @property
    def weather(self) -> Weather:
        return weather_for(self.stage)

    @property
    def quota(self) -> int:
        return S.QUOTA_FIRST + S.QUOTA_STEP * (self.stage - 1)

    def _difficulty(self) -> float:
        return (self.stage - 1) / max(1, self.stages - 1) if self.stage <= self.stages else 1.0

    @property
    def curve_scale(self) -> float:
        return min(1.0, 0.35 + 0.13 * (self.stage - 1))

    def curvature(self, s: float) -> float:
        """Road curvature at distance ``s`` in units of S.CURVE_MAX (+ = to the right)."""
        return self.track.curvature(s) * self.curve_scale

    @property
    def view_range(self) -> float:
        return S.VIEW_RANGE * self.weather.visibility

    @property
    def done(self) -> bool:
        return self.outcome != ""

    @property
    def finished(self) -> bool:
        return self.outcome == "finished"

    @property
    def spacing(self) -> float:
        d = self._difficulty()
        return S.SPACING_FIRST + (S.SPACING_LAST - S.SPACING_FIRST) * d

    # ----------------------------------------------------------------- traffic
    def _fill_traffic(self) -> None:
        d = self._difficulty()
        low = S.TRAFFIC_SPEED[0] + (S.TRAFFIC_SPEED_LAST[0] - S.TRAFFIC_SPEED[0]) * d
        high = S.TRAFFIC_SPEED[1] + (S.TRAFFIC_SPEED_LAST[1] - S.TRAFFIC_SPEED[1]) * d
        while self._cursor < self.s + S.SPAWN_FAR:
            self._cursor += self.rng.uniform(0.6, 1.4) * self.spacing
            lanes = list(range(S.LANES))
            self.rng.shuffle(lanes)
            for lane in lanes:
                if all(c.lane != lane or abs(c.s - self._cursor) > 35.0 for c in self.cars):
                    self.cars.append(Car(self._cursor, lane, S.MAX_SPEED * self.rng.uniform(low, high),
                                         self.rng.randrange(6)))
                    break

    def _move_traffic(self, dt: float) -> None:
        for lane in range(S.LANES):             # nobody drives through the car in front of it
            front = None
            for car in sorted((c for c in self.cars if c.lane == lane), key=lambda c: -c.s):
                if front is not None and front.s - car.s < S.CAR_LENGTH * 2.5:
                    car.v = min(car.v, front.v)
                front = car
        for car in self.cars:
            car.s += car.v * dt

    # ------------------------------------------------------------------- steps
    def step_action(self, action: int) -> FrameResult:
        steer, pedal = Action(int(action)).decode()
        return self.step(steer, pedal)

    def step(self, steer: int, pedal: int) -> FrameResult:
        """Advance one physics frame. ``steer`` -1/0/+1 (left/straight/right), ``pedal`` +1 gas,
        0 coast, -1 brake."""
        if self.done:
            return FrameResult(0, 0, False, False, False, True, self.finished)
        dt, weather = S.DT, self.weather
        self.steer = int(steer)
        spinning = self.recover > 0.0
        # --- speed
        if pedal > 0 and not spinning:
            self.v += S.ACCEL * dt
        elif pedal < 0:
            self.v -= S.BRAKE * weather.grip * dt
        else:
            self.v -= S.DRAG * dt
        self.offroad = abs(self.x) > S.ROAD_HALF + 0.3
        if self.offroad and self.v > S.OFFROAD_SPEED:
            self.v -= S.OFFROAD_DRAG * dt
        self.v = min(max(self.v, 0.0), S.MAX_SPEED)
        # --- sideways: steering against the push of the bend
        authority = min(1.0, self.v / S.STEER_FULL_SPEED) * weather.grip * (0.4 if spinning else 1.0)
        drift = -self.curvature(self.s + 10.0) * S.CURVE_MAX * self.v * S.DRIFT_LENGTH
        self.x += (steer * S.LAT_SPEED * authority + drift) * dt
        self.s += self.v * dt
        crashed = False
        if abs(self.x) > S.WALL:                                    # trees / rocks beside the road
            self.x = max(-S.WALL, min(S.WALL, self.x))
            if self.invulnerable <= 0.0:
                crashed = self._crash(self.v * 0.5)
        # --- traffic
        self._move_traffic(dt)
        if self.invulnerable <= 0.0:
            for car in self.cars:
                if abs(car.s - self.s) < S.CAR_LENGTH and abs(car.x - self.x) < 2 * S.CAR_HALF_WIDTH:
                    self.cars.remove(car)
                    crashed = self._crash(min(self.v, car.v)) or crashed
                    break
        overtaken = passed_by = 0
        for car in self.cars:
            if not car.behind and car.s < self.s - S.CAR_LENGTH:
                car.behind = True
                overtaken += 1
            elif car.behind and car.s > self.s + S.CAR_LENGTH:
                car.behind = False
                passed_by += 1
        self.cars = [c for c in self.cars if c.s > self.s - S.CULL_BEHIND]
        self._fill_traffic()
        self.overtakes += overtaken
        self.passed_by += passed_by
        net = overtaken - passed_by
        before = self.progress
        self.progress = max(0, self.progress + net)
        self.score = max(0, self.score + (self.progress - before))
        # --- timers, stage logic
        self.recover = max(0.0, self.recover - dt)
        self.invulnerable = max(0.0, self.invulnerable - dt)
        self.stage_time -= dt
        self.frames += 1
        stage_cleared = done = finished = False
        if self.progress >= self.quota:
            stage_cleared = True
            if self.stage >= self.stages:
                self.outcome, done, finished = "finished", True, True
            else:
                self.stage += 1
                self.progress = 0
                self.stage_time = S.STAGE_TIME
        elif self.stage_time <= 0.0:
            self.outcome, done = "game over", True
        return FrameResult(overtaken, passed_by, crashed, self.offroad, stage_cleared, done, finished)

    def _crash(self, remaining_speed: float) -> bool:
        self.v = min(self.v, remaining_speed * S.CRASH_SPEED_FACTOR)
        self.recover = S.RECOVER_TIME
        self.invulnerable = S.INVULNERABLE_TIME
        self.crashes += 1
        return True
