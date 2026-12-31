import random
from collections import deque
from typing import Deque, List, NamedTuple, Optional, Set, Tuple

from game import settings as S
from game.action import Direction, VECTORS, turn

Cell = Tuple[int, int]


class StepResult(NamedTuple):
    ate: bool
    died: bool
    won: bool
    reason: str = ""            # "wall", "body" or "starved" when died


class SnakeWorld:
    """The rules of Snake on a ``cols`` x ``rows`` board (no pygame, no learning).

    The snake moves one cell per call to ``advance``/``move``. Eating food grows it by one and
    scores a point. Hitting a wall or its own body kills it; so does wandering for
    ``starve_factor * cells`` moves without eating (this ends endless loops). Filling the whole
    board wins. The cell the tail is leaving may be entered on the same move.
    """

    def __init__(self, cols: int = S.DEFAULT_GRID, rows: Optional[int] = None,
                 seed: Optional[int] = None, starve_factor: float = S.STARVE_FACTOR):
        rows = cols if rows is None else rows
        if min(cols, rows) < S.MIN_GRID:
            raise ValueError(f"the board must be at least {S.MIN_GRID}x{S.MIN_GRID}")
        self.cols, self.rows = int(cols), int(rows)
        self.starve_factor = float(starve_factor)
        self.rng = random.Random(seed)
        self.body: Deque[Cell] = deque()        # head first
        self.occupied: Set[Cell] = set()
        self.direction = Direction.RIGHT
        self.food: Optional[Cell] = None
        self.score = 0
        self.steps = 0
        self.hunger = 0                         # moves since the last meal
        self.alive = True
        self.won = False
        self.reason = ""
        self.reset(seed)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = random.Random(seed)
        while True:                              # random head, heading and a body behind it
            head = (self.rng.randrange(self.cols), self.rng.randrange(self.rows))
            direction = Direction(self.rng.randrange(4))
            dx, dy = VECTORS[int(direction)]
            cells = [(head[0] - k * dx, head[1] - k * dy) for k in range(S.START_LENGTH)]
            ahead = (head[0] + dx, head[1] + dy)
            if all(self._inside(c) for c in cells + [ahead]):
                break
        self.body = deque(cells)
        self.occupied = set(cells)
        self.direction = direction
        self.score = self.steps = self.hunger = 0
        self.alive, self.won, self.reason = True, False, ""
        self.food = None
        self._place_food()

    def _place_food(self) -> None:
        free = [(x, y) for y in range(self.rows) for x in range(self.cols)
                if (x, y) not in self.occupied]
        self.food = self.rng.choice(free) if free else None

    # ----------------------------------------------------------------- queries
    @property
    def length(self) -> int:
        return len(self.body)

    @property
    def head(self) -> Cell:
        return self.body[0]

    @property
    def starve_limit(self) -> int:
        return max(1, int(self.starve_factor * self.cols * self.rows))

    def _inside(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.cols and 0 <= cell[1] < self.rows

    def is_blocked(self, cell: Cell) -> bool:
        """True if a snake head entering ``cell`` now would die (the tail cell counts as free)."""
        if not self._inside(cell):
            return True
        return cell in self.occupied and cell != self.body[-1]

    def search(self, start: Cell) -> Tuple[int, Optional[int], bool]:
        """Breadth-first search for a head standing on ``start`` after its first move.

        It knows the body keeps moving: the body cell ``i`` steps behind the head is free again
        once ``length - i`` moves have passed. Returns
        ``(cells reachable, moves to reach the food from the old head or None, tail reachable)``.
        """
        if self.is_blocked(start):
            return 0, None, False
        length = self.length
        free_at = {cell: length - i for i, cell in enumerate(self.body)}
        tail = self.body[-1]
        dist = {start: 1}
        todo = deque([start])
        while todo:
            cell = todo.popleft()
            t = dist[cell] + 1
            for dx, dy in VECTORS:
                nxt = (cell[0] + dx, cell[1] + dy)
                if nxt in dist or not self._inside(nxt) or t < free_at.get(nxt, 0):
                    continue
                dist[nxt] = t
                todo.append(nxt)
        return len(dist), dist.get(self.food), tail in dist

    def safe_after_eating(self, first_cell: Cell) -> bool:
        """Look ahead: move to ``first_cell``, then walk the shortest path to the food and eat
        it. Is the snake then still able to reach its own tail (i.e. not trapped)?
        False when the food cannot be reached or ``first_cell`` is deadly."""
        if self.food is None or self.is_blocked(first_cell):
            return False
        body = deque(self.body)
        ate = first_cell == self.food
        body.appendleft(first_cell)
        if not ate:
            body.pop()
            path = self._shortest_path(body, self.food)
            if path is None:
                return False
            for cell in path:
                body.appendleft(cell)
                if cell != self.food:
                    body.pop()
        return self._reaches(body, body[-1])

    def _shortest_path(self, body, goal: Cell):
        """Cells to walk (excluding the head) to ``goal``, treating every body cell except the
        tail as a wall. None if there is no way."""
        blocked = set(body)
        blocked.discard(body[-1])
        head = body[0]
        parent = {head: None}
        todo = deque([head])
        while todo:
            cell = todo.popleft()
            if cell == goal:
                path = []
                while cell != head:
                    path.append(cell)
                    cell = parent[cell]
                return path[::-1]
            for dx, dy in VECTORS:
                nxt = (cell[0] + dx, cell[1] + dy)
                if nxt not in parent and self._inside(nxt) and nxt not in blocked:
                    parent[nxt] = cell
                    todo.append(nxt)
        return None

    def _reaches(self, body, target: Cell) -> bool:
        blocked = set(body)
        blocked.discard(target)
        head = body[0]
        seen = {head}
        todo = deque([head])
        while todo:
            cell = todo.popleft()
            for dx, dy in VECTORS:
                nxt = (cell[0] + dx, cell[1] + dy)
                if nxt == target:
                    return True
                if nxt not in seen and self._inside(nxt) and nxt not in blocked:
                    seen.add(nxt)
                    todo.append(nxt)
        return False

    def flood(self, start: Cell) -> Tuple[int, bool]:
        """(number of cells reachable from ``start``, whether the food is among them)."""
        area, food_distance, _ = self.search(start)
        return area, food_distance is not None

    # ------------------------------------------------------------------- moves
    def advance(self, action: int) -> StepResult:
        """Move relative to the current heading (see ``game.action.Action``)."""
        return self.move(turn(self.direction, action))

    def move(self, direction: int) -> StepResult:
        """Move one cell in an absolute direction."""
        if not self.alive:
            return StepResult(False, True, self.won, self.reason)
        self.direction = Direction(int(direction))
        dx, dy = self.direction.vector
        new = (self.body[0][0] + dx, self.body[0][1] + dy)
        self.steps += 1
        self.hunger += 1
        if not self._inside(new):
            return self._die("wall")
        ate = new == self.food
        tail = None
        if not ate:
            tail = self.body.pop()
            self.occupied.discard(tail)
        if new in self.occupied:
            if tail is not None:                 # put the tail back: the snake did not move
                self.body.append(tail)
                self.occupied.add(tail)
            return self._die("body")
        self.body.appendleft(new)
        self.occupied.add(new)
        if ate:
            self.score += 1
            self.hunger = 0
            self._place_food()
            if self.food is None:
                self.alive, self.won = False, True
                return StepResult(True, False, True)
        elif self.hunger > self.starve_limit:
            return self._die("starved")
        return StepResult(ate, False, False)

    def _die(self, reason: str) -> StepResult:
        self.alive, self.reason = False, reason
        return StepResult(False, True, False, reason)

    def cells(self) -> List[Cell]:
        return list(self.body)
