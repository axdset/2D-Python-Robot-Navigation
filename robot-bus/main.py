"""
ROBOT SCHOOL BUS
================
A robot bus drives itself from home to school on a grid map.

It starts each attempt knowing only where the school is. It sees 4 cells
around itself, remembers what it sees, and re-plans with A* on every tick.

Tiles:    road, wall (buildings/fields), traffic light, crosswalk
Traffic:  cars and buses drive around, lights cycle, people cross the street
Timer:    each attempt has a time limit; a trip allows up to 5 attempts
Learning: the bus learns how long red lights and crosswalks usually take,
          and saves that to brain.json next to this file

Keys:
  R  new trip            SPACE  pause / resume
  T  train 200 trips     A      auto-start the next trip on / off
  F  show the full map   X      wipe the brain
  +  faster              -      slower
"""

import heapq
import json
import math
import os
import random
import tkinter as tk
from collections import deque

# ---------------------------------------------------------------- settings
COLS, ROWS = 40, 28
CELL = 20                     # pixels per grid cell
SENSOR_RANGE = 4              # how many cells away the bus can see
LIGHT_GREEN = 14              # ticks a light stays green...
LIGHT_RED = 10                # ...then red
PED_CHANCE = 0.04             # chance per tick that people start crossing
PED_TIME = (5, 10)            # how many ticks they take
EXTRA_CROSSWALKS = 7          # random crosswalks added to the fixed ones
NUM_CARS = 8
NUM_BUSES = 2
TIME_FACTOR = 2.5             # time limit = best time * TIME_FACTOR + TIME_BONUS
TIME_BONUS = 120
MAX_ATTEMPTS = 5
START_DELAY_MS = 60           # milliseconds between ticks

UNKNOWN_COST = 1.0            # the bus guesses that unseen cells are open road
TILE_LR = 0.25                # learning rate
BRAIN_VERSION = 4
BRAIN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brain.json")

# -------------------------------------------------- tile types, directions
ROAD, WALL, LIGHT, CROSS = 0, 1, 2, 3
UNKNOWN = -1                  # only used in the bus's own memory
PASSABLE = (ROAD, LIGHT, CROSS)

DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

COLORS = {
    "bg": "#15171c",
    "unknown": "#1c1f26",
    "road": "#c9ccd3",
    "wall": "#4a4f5a",
    "cross": "#8f949e",
    "hidden_road": "#3d424d",
    "hidden_wall": "#22252d",
    "hidden_cross": "#343842",
    "red": "#eb5757",
    "green": "#27ae60",
    "trail": "#8ec9f5",
    "plan": "#f2994a",
    "robot": "#ffc82c",
    "bus": "#f2882f",
    "ped": "#ff6b3d",
    "goal": "#27ae60",
    "start": "#9b51e0",
    "sensor": "#2f80ed",
    "route": "#4285f4",
    "text": "#f2f2f2",
    "muted": "#9aa0ab",
    "chart_dot": "#5b6270",
    "chart_line": "#27ae60",
}
CAR_COLORS = ["#2d9cdb", "#bb6bd9", "#6fcf97", "#e0567a", "#56ccf2", "#7a6ff0", "#3a7d5c"]

# --------------------------------------------------------------- the roads
# East is right, north is up.
# To change a road, edit its corner points here.
HOME = (35, 11)
SCHOOL = (3, 15)

ROADS = [                     # (name, corner points, width)
    ("Home St", [(35, 11), (35, 14), (28, 14)], 1),
    ("Highway", [(37, 2), (28, 14), (20, 26)], 2),
    ("North Rd", [(12, 2), (20, 8), (31, 10), (37, 18)], 1),
    ("Middle St", [(28, 14), (20, 15)], 1),
    ("Center St", [(20, 12), (20, 19), (16, 26)], 1),
    ("South Pike", [(3, 20), (12, 19), (24, 20), (36, 25)], 1),
    ("West St", [(2, 6), (12, 7), (20, 8)], 1),
    ("Hill St", [(12, 7), (16, 12), (20, 12)], 1),
    ("Cross Rd", [(12, 7), (12, 19)], 1),
    ("Short Rd", [(3, 12), (12, 13)], 1),
    ("School Rd", [(6, 2), (3, 12), (3, 25)], 1),
]

# Only drawn in the F view, for comparison. The bus never reads it.
REFERENCE_ROUTE = [(35, 11), (35, 14), (28, 14), (20, 15), (20, 19), (12, 19), (3, 20), (3, 15)]

FIXED_CROSSWALKS = [(3, 17), (20, 17), (8, 7)]   # by the school, Center St, West St


# ----------------------------------------------------------- map functions
def neighbors(x, y):
    """The up-to-4 cells next to (x, y)."""
    for dx, dy in DIRS:
        nx, ny = x + dx, y + dy
        if 0 <= nx < COLS and 0 <= ny < ROWS:
            yield nx, ny


def staircase(a, b):
    """Turn a straight line into cells that connect left/right/up/down."""
    (x, y), (x1, y1) = a, b
    tdx, tdy = abs(x1 - x) or 1, abs(y1 - y) or 1
    sx = 1 if x1 > x else -1
    sy = 1 if y1 > y else -1
    cells = [(x, y)]
    while (x, y) != (x1, y1):
        if abs(x1 - x) / tdx >= abs(y1 - y) / tdy:
            x += sx
        else:
            y += sy
        cells.append((x, y))
    return cells


def build_roads():
    """Return the grid, plus which road(s) each road cell belongs to."""
    world = [[WALL] * COLS for _ in range(ROWS)]
    road_ids = {}
    for i, (_name, pts, width) in enumerate(ROADS):
        for a, b in zip(pts, pts[1:]):
            vertical = abs(b[1] - a[1]) > abs(b[0] - a[0])
            for x, y in staircase(a, b):
                cells = [(x, y)]
                if width == 2:
                    cells.append((x + 1, y) if vertical else (x, y + 1))
                for cx, cy in cells:
                    if 0 < cx < COLS - 1 and 0 < cy < ROWS - 1:
                        world[cy][cx] = ROAD
                        road_ids.setdefault((cx, cy), set()).add(i)
    return world, road_ids


def bfs(world, start, allowed):
    """Steps from start to every reachable cell. Handy for testing the map."""
    dist = {start: 0}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for n in neighbors(*cell):
            if n not in dist and world[n[1]][n[0]] in allowed:
                dist[n] = dist[cell] + 1
                queue.append(n)
    return dist


# Average extra wait per tile. Only used to set a fair time limit.
AVG_WAIT = {ROAD: 0, LIGHT: LIGHT_RED ** 2 / (2 * (LIGHT_GREEN + LIGHT_RED)), CROSS: 2}


def shortest_time(world, start, goal):
    """Dijkstra on the real map: the best time if the bus knew every road."""
    best = {start: 0}
    pq = [(0, start)]
    while pq:
        time, cell = heapq.heappop(pq)
        if cell == goal:
            return time
        if time > best[cell]:
            continue
        for n in neighbors(*cell):
            tile = world[n[1]][n[0]]
            if tile not in PASSABLE:
                continue
            new = time + 1 + AVG_WAIT[tile]
            if new < best.get(n, math.inf):
                best[n] = new
                heapq.heappush(pq, (new, n))
    return None


def generate_map():
    """Build one trip's map. Roads are fixed; lights and crosswalks vary."""
    world, road_ids = build_roads()
    start, goal = HOME, SCHOOL

    def near_ends(c, d):
        return any(abs(c[0] - e[0]) + abs(c[1] - e[1]) <= d for e in (start, goal))

    # Lights: each group of touching intersection cells shares one timing.
    junction = {c for c, ids in road_ids.items() if len(ids) >= 2 and not near_ends(c, 1)}
    lights = {}
    seen = set()
    for cell in sorted(junction):
        if cell in seen:
            continue
        offset = random.randrange(LIGHT_GREEN + LIGHT_RED)
        queue = deque([cell])
        seen.add(cell)
        while queue:
            c = queue.popleft()
            lights[c] = offset
            world[c[1]][c[0]] = LIGHT
            for n in neighbors(*c):
                if n in junction and n not in seen:
                    seen.add(n)
                    queue.append(n)

    # Crosswalks: only on straight pieces of plain road.
    def straight(c):
        if world[c[1]][c[0]] != ROAD:
            return False
        opts = [n for n in neighbors(*c) if world[n[1]][n[0]] in PASSABLE]
        return len(opts) == 2 and (opts[0][0] == opts[1][0] or opts[0][1] == opts[1][1])

    spots = [c for c in road_ids if straight(c) and not near_ends(c, 1)
             and not any(n in lights for n in neighbors(*c))]
    random.shuffle(spots)
    crosswalks = [c for c in FIXED_CROSSWALKS if world[c[1]][c[0]] == ROAD]
    for c in spots:
        if len(crosswalks) >= len(FIXED_CROSSWALKS) + EXTRA_CROSSWALKS:
            break
        if all(abs(c[0] - o[0]) + abs(c[1] - o[1]) >= 4 for o in crosswalks):
            crosswalks.append(c)
    for x, y in crosswalks:
        world[y][x] = CROSS

    limit = int(shortest_time(world, start, goal) * TIME_FACTOR + TIME_BONUS)
    return world, start, goal, lights, crosswalks, limit


# ----------------------------------------------------------------- traffic
class Traffic:
    """Everything that moves (except the robot bus) and the lights."""

    def __init__(self, world, lights, crosswalks, start):
        self.world = world
        self.lights = lights
        self.peds = {c: 0 for c in crosswalks}    # ticks until they're across
        self.t = 0
        cells = [(x, y) for y in range(ROWS) for x in range(COLS)
                 if world[y][x] == ROAD and abs(x - start[0]) + abs(y - start[1]) > 5]
        random.shuffle(cells)
        self.vehicles = []
        for i, cell in enumerate(cells[:NUM_CARS + NUM_BUSES]):
            kind = "bus" if i < NUM_BUSES else "car"
            color = COLORS["bus"] if kind == "bus" else random.choice(CAR_COLORS)
            self.vehicles.append({"pos": cell, "prev": None, "kind": kind, "color": color})

    def is_red(self, cell):
        offset = self.lights.get(cell)
        return offset is not None and (self.t + offset) % (LIGHT_GREEN + LIGHT_RED) >= LIGHT_GREEN

    def vehicle_at(self, cell):
        for v in self.vehicles:
            if v["pos"] == cell:
                return v
        return None

    def blocked(self, cell):
        """Why the bus can't enter this cell right now, or None if it can."""
        if self.is_red(cell):
            return "red"
        if self.peds.get(cell, 0) > 0:
            return "ped"
        v = self.vehicle_at(cell)
        return v["kind"] if v else None

    def step(self, robot_pos):
        self.t += 1
        for c in self.peds:
            if self.peds[c] > 0:
                self.peds[c] -= 1
            elif c != robot_pos and random.random() < PED_CHANCE:
                self.peds[c] = random.randint(*PED_TIME)

        taken = {v["pos"] for v in self.vehicles}
        for v in self.vehicles:
            if v["kind"] == "bus" and self.t % 2:
                continue                          # buses go half speed
            if random.random() < 0.15:
                continue                          # drivers hesitate sometimes
            pos = v["pos"]
            opts = [n for n in neighbors(*pos) if self.world[n[1]][n[0]] != WALL]
            forward = [n for n in opts if n != v["prev"]] or opts
            target = random.choice(forward)
            if self.is_red(target) or self.peds.get(target, 0) > 0:
                continue
            if target in taken or target == robot_pos:
                # Turn off or back up, so nobody gets stuck head-on.
                free = [n for n in opts if n not in taken and n != robot_pos
                        and not self.is_red(n) and self.peds.get(n, 0) == 0]
                if not free:
                    continue
                target = random.choice(free)
            taken.discard(pos)
            taken.add(target)
            v["prev"], v["pos"] = pos, target


# ------------------------------------------------------------------- brain
class Brain:
    """What the bus learns. Kept between trips in brain.json."""

    def __init__(self):
        self.reset_values()
        self.load()

    def reset_values(self):
        self.tile_cost = {LIGHT: 0.0, CROSS: 0.0}   # learned extra wait
        self.history = []                           # total ticks per trip
        self.records = []                           # [solved, stops, timeouts]

    def learn_tile(self, tile, waited):
        self.tile_cost[tile] += TILE_LR * (waited - self.tile_cost[tile])

    def step_cost(self, tile):
        return 1 + self.tile_cost.get(tile, 0.0)

    def record_map(self, ticks, solved, stops, timeouts):
        self.history.append(ticks)
        self.records.append([solved, stops, timeouts])

    def save(self):
        try:
            with open(BRAIN_FILE, "w") as f:
                json.dump({"version": BRAIN_VERSION,
                           "tile_cost": {str(k): v for k, v in self.tile_cost.items()},
                           "history": self.history[-2000:],
                           "records": self.records[-2000:]}, f)
        except OSError:
            pass

    def load(self):
        try:
            with open(BRAIN_FILE) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        if not isinstance(data, dict) or data.get("version") != BRAIN_VERSION:
            return
        self.tile_cost = {int(k): v for k, v in data.get("tile_cost", {}).items()} or self.tile_cost
        self.history = data.get("history", [])
        self.records = data.get("records", [])

    def wipe(self):
        self.reset_values()
        self.save()


# --------------------------------------------------------------- robot bus
class Robot:
    """The bus for one attempt. Its map memory starts blank every time."""

    def __init__(self, start, goal, brain):
        self.pos = start
        self.start = start
        self.goal = goal
        self.brain = brain
        self.known = [[UNKNOWN] * COLS for _ in range(ROWS)]
        self.trail = [start]
        self.plan = []
        self.ticks = 0
        self.waited = 0            # at the current light or crosswalk
        self.stop_reason = None
        self.stops = 0
        self.car_wait = 0          # ticks stuck behind a vehicle
        self.avoid = {}            # cell -> tick when we stop avoiding it

    # --- seeing
    def sense(self, world):
        x, y = self.pos
        for cy in range(max(0, y - SENSOR_RANGE), min(ROWS, y + SENSOR_RANGE + 1)):
            for cx in range(max(0, x - SENSOR_RANGE), min(COLS, x + SENSOR_RANGE + 1)):
                if self.known[cy][cx] != UNKNOWN:
                    continue
                if (cx - x) ** 2 + (cy - y) ** 2 > SENSOR_RANGE ** 2:
                    continue
                if self._line_of_sight(world, self.pos, (cx, cy)):
                    self.known[cy][cx] = world[cy][cx]

    def can_see(self, cell):
        return ((cell[0] - self.pos[0]) ** 2 + (cell[1] - self.pos[1]) ** 2 <= SENSOR_RANGE ** 2
                and self.known[cell[1]][cell[0]] != UNKNOWN)

    @staticmethod
    def _line_of_sight(world, a, b):
        """Bresenham's line: False if a building is in the way."""
        (x, y), (x1, y1) = a, b
        dx, dy = abs(x1 - x), -abs(y1 - y)
        sx = 1 if x < x1 else -1
        sy = 1 if y < y1 else -1
        err = dx + dy
        while (x, y) != (x1, y1):
            if (x, y) != a and world[y][x] == WALL:
                return False
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x += sx
            if e2 <= dx:
                err += dx
                y += sy
        return True

    # --- planning
    def _step_cost(self, cell):
        tile = self.known[cell[1]][cell[0]]
        if tile == WALL:
            return None
        cost = UNKNOWN_COST if tile == UNKNOWN else self.brain.step_cost(tile)
        if self.avoid.get(cell, 0) > self.ticks:
            cost += 40
        return cost

    def think(self):
        """A*: the cheapest route to school using what the bus knows."""
        gx, gy = self.goal
        prev = {}
        dist = {self.pos: 0}
        pq = [(0, 0, self.pos)]
        while pq:
            _f, d, cell = heapq.heappop(pq)
            if cell == self.goal:
                break
            if d > dist[cell]:
                continue
            for n in neighbors(*cell):
                cost = self._step_cost(n)
                if cost is None:
                    continue
                new = d + cost
                if new < dist.get(n, math.inf):
                    dist[n] = new
                    prev[n] = cell
                    heapq.heappush(pq, (new + abs(n[0] - gx) + abs(n[1] - gy), new, n))
        if self.goal not in dist:
            self.plan = []
            return
        path = []
        cell = self.goal
        while cell != self.pos:
            path.append(cell)
            cell = prev[cell]
        self.plan = path[::-1]

    # --- driving
    def tick(self, world, traffic):
        """One tick. Returns "goal", "stuck" or None."""
        self.ticks += 1
        self.think()
        if not self.plan:
            return "stuck"
        nxt = self.plan[0]
        reason = traffic.blocked(nxt)
        if reason:
            if self.stop_reason is None:
                self.stops += 1
            self.stop_reason = reason
            if reason in ("red", "ped"):
                self.waited += 1
            else:
                self.car_wait += 1
                if self.car_wait >= 3:
                    self.avoid[nxt] = self.ticks + 15
                    self.car_wait = 0
            return None
        self.plan.pop(0)
        tile = world[nxt[1]][nxt[0]]
        if tile == WALL:                          # safety check
            self.known[nxt[1]][nxt[0]] = WALL
            return None
        if tile in (LIGHT, CROSS):
            self.brain.learn_tile(tile, self.waited)
        self.waited = 0
        self.car_wait = 0
        self.stop_reason = None
        self.pos = nxt
        self.trail.append(nxt)
        self.sense(world)
        return "goal" if self.pos == self.goal else None


# ---------------------------------------------------------------- one trip
class Game:
    """One trip: the same map and traffic for up to MAX_ATTEMPTS attempts."""

    def __init__(self, brain):
        self.brain = brain
        (self.world, self.start, self.goal,
         self.lights, self.crosswalks, self.time_limit) = generate_map()
        self.traffic = Traffic(self.world, self.lights, self.crosswalks, self.start)
        self.attempt = 1
        self.total_ticks = 0
        self.total_stops = 0
        self.timeouts = 0
        self.result = None                        # "solved" or "failed"
        self.last_event = None
        self.last_event_pos = None
        self.robot = self.new_robot()

    def new_robot(self):
        r = Robot(self.start, self.goal, self.brain)
        r.sense(self.world)
        return r

    def time_left(self):
        return self.time_limit - self.robot.ticks

    def tick(self):
        if self.result:
            return None
        r = self.robot
        self.traffic.step(r.pos)
        ev = r.tick(self.world, self.traffic)
        self.total_ticks += 1
        if ev is None and self.time_left() <= 0:
            ev = "timeout"
        self.last_event = ev
        if ev is None:
            return None
        self.last_event_pos = r.pos
        self.total_stops += r.stops
        if ev == "goal":
            self._finish(True)
            return ev
        self.timeouts += 1
        if self.attempt >= MAX_ATTEMPTS:
            self._finish(False)
        else:
            self.attempt += 1
            self.robot = self.new_robot()
        return ev

    def _finish(self, solved):
        self.result = "solved" if solved else "failed"
        self.brain.record_map(self.total_ticks, solved, self.total_stops, self.timeouts)


def run_game(brain):
    """Play a whole trip as fast as possible, with no drawing."""
    game = Game(brain)
    while game.result is None:
        game.tick()
    return game


# ------------------------------------------------------------------ window
STOP_TEXT = {"red": "STOP: red light", "ped": "STOP: people crossing",
             "car": "STOP: car ahead", "bus": "STOP: bus ahead"}


class App:
    CHART_W = 320

    def __init__(self, root):
        self.root = root
        root.title("Robot School Bus")
        root.configure(bg=COLORS["bg"])
        self.brain = Brain()

        self.info = tk.Label(root, bg=COLORS["bg"], fg=COLORS["text"],
                             font=("Helvetica", 13), anchor="w")
        self.info.pack(fill="x", padx=10, pady=(8, 4))
        body = tk.Frame(root, bg=COLORS["bg"])
        body.pack(padx=10)
        self.canvas = tk.Canvas(body, width=COLS * CELL, height=ROWS * CELL,
                                bg=COLORS["unknown"], highlightthickness=0)
        self.canvas.pack(side="left")
        self.side = tk.Canvas(body, width=self.CHART_W, height=ROWS * CELL,
                              bg=COLORS["bg"], highlightthickness=0)
        self.side.pack(side="left", padx=(10, 0))
        tk.Label(root, bg=COLORS["bg"], fg=COLORS["muted"], font=("Helvetica", 11), anchor="w",
                 text="R new trip   SPACE pause   T train 200   A auto   "
                      "F full map   X wipe brain   + faster   - slower"
                 ).pack(fill="x", padx=10, pady=(4, 8))

        binds = {
            "<r>": self.reset,
            "<space>": self.toggle_pause,
            "<a>": self.toggle_auto,
            "<f>": self.toggle_reveal,
            "<x>": self.wipe,
            "<t>": lambda: self.start_training(200),
            "<plus>": lambda: self.change_speed(0.7),
            "<equal>": lambda: self.change_speed(0.7),
            "<minus>": lambda: self.change_speed(1.4),
        }
        for key, fn in binds.items():
            root.bind(key, lambda _e, fn=fn: fn())

        self.delay = START_DELAY_MS
        self.paused = False
        self.reveal = False                       # the F "cheat" view
        self.auto = True
        self.training = 0                         # trips left to train
        self.train_total = 0
        self.timer = None
        self.flash = None                         # (text, color)
        self.reset()

    # --- controls
    def schedule(self, ms, fn):
        """Only one timer is ever waiting, so ticks never double up."""
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.timer = self.root.after(int(ms), fn)

    def reset(self):
        if self.training:
            return
        self.game = Game(self.brain)
        self.paused = False
        self.flash = None
        self.draw()
        self.schedule(self.delay, self.tick)

    def toggle_pause(self):
        self.paused = not self.paused
        self.redraw()

    def toggle_auto(self):
        self.auto = not self.auto
        self.redraw()
        if self.auto and self.game.result and not self.training:
            self.schedule(1500, self.reset)
        elif not self.auto and self.game.result and self.timer is not None and not self.training:
            self.root.after_cancel(self.timer)
            self.timer = None

    def toggle_reveal(self):
        self.reveal = not self.reveal
        self.redraw()

    def redraw(self):
        if not self.training:
            self.draw()

    def change_speed(self, factor):
        self.delay = min(1000, max(1, self.delay * factor))

    def wipe(self):
        if self.training:
            return
        self.brain.wipe()
        self.reset()

    def start_training(self, n):
        if self.training:
            return
        self.training = self.train_total = n
        self.schedule(1, self.train_chunk)

    def train_chunk(self):
        """A few trips at a time, so the window stays responsive."""
        self.timer = None
        for _ in range(min(3, self.training)):
            run_game(self.brain)
            self.training -= 1
        self.draw_side()
        self.info.config(text=f"Training... {self.train_total - self.training}/{self.train_total}")
        if self.training:
            self.schedule(1, self.train_chunk)
        else:
            self.brain.save()
            self.reset()

    # --- main loop
    def tick(self):
        self.timer = None
        if self.paused:
            self.schedule(100, self.tick)
            return
        self.flash = None
        ev = self.game.tick()
        if ev == "goal":
            self.brain.save()
            self.flash = ("ARRIVED AT SCHOOL!", COLORS["green"])
            self.draw()
            if self.auto:
                self.schedule(1500, self.reset)
            return
        if ev:
            text = "OUT OF TIME!" if ev == "timeout" else "NO ROUTE FOUND!"
            if self.game.result == "failed":
                self.brain.save()
                self.flash = (text + " Trip failed.", COLORS["red"])
                self.draw(self.game.last_event_pos)
                if self.auto:
                    self.schedule(1500, self.reset)
                return
            self.flash = (text + " Trying again...", COLORS["red"])
            self.draw(self.game.last_event_pos)
            self.schedule(max(700, self.delay), self.tick)
            return
        self.draw()
        self.schedule(self.delay, self.tick)

    # --- drawing helpers
    def rect(self, x, y, color, inset=0, oval=False, outline="", width=1):
        x0, y0 = x * CELL + inset, y * CELL + inset
        x1, y1 = (x + 1) * CELL - inset, (y + 1) * CELL - inset
        shape = self.canvas.create_oval if oval else self.canvas.create_rectangle
        shape(x0, y0, x1, y1, fill=color, outline=outline, width=width)

    def center(self, cell):
        return (cell[0] + 0.5) * CELL, (cell[1] + 0.5) * CELL

    def crosswalk_stripes(self, x, y, horizontal):
        px, py = x * CELL, y * CELL
        for i in range(3):
            o = 3 + i * 6
            box = (px + o, py + 2, px + o + 3, py + CELL - 2) if horizontal else \
                  (px + 2, py + o, px + CELL - 2, py + o + 3)
            self.canvas.create_rectangle(*box, fill="#ffffff", outline="")

    # --- drawing the map
    def draw(self, event_pos=None):
        c, g = self.canvas, self.game
        r, tr = g.robot, g.traffic
        c.delete("all")
        seen = {ROAD: COLORS["road"], LIGHT: COLORS["road"],
                WALL: COLORS["wall"], CROSS: COLORS["cross"]}
        hidden = {ROAD: COLORS["hidden_road"], LIGHT: COLORS["hidden_road"],
                  WALL: COLORS["hidden_wall"], CROSS: COLORS["hidden_cross"]}

        for y in range(ROWS):
            for x in range(COLS):
                k = r.known[y][x]
                if k != UNKNOWN:
                    self.rect(x, y, seen[k])
                elif self.reveal:
                    k = g.world[y][x]
                    self.rect(x, y, hidden[k])
                else:
                    continue
                if k == CROSS:
                    horizontal = any(0 <= nx < COLS and g.world[y][nx] in PASSABLE
                                     for nx in (x - 1, x + 1))
                    self.crosswalk_stripes(x, y, horizontal)
                elif k == LIGHT:
                    self.rect(x, y, COLORS["red" if tr.is_red((x, y)) else "green"], 5, oval=True)

        if self.reveal:
            pts = [v for cell in REFERENCE_ROUTE for v in self.center(cell)]
            c.create_line(*pts, fill=COLORS["route"], width=3, dash=(6, 4))
            for name, way, _w in ROADS:
                i = (len(way) - 1) // 2
                (ax, ay), (bx, by) = self.center(way[i]), self.center(way[i + 1])
                c.create_text((ax + bx) / 2, (ay + by) / 2 - 12, text=name,
                              fill=COLORS["text"], font=("Helvetica", 10, "bold"))

        for x, y in r.trail:
            self.rect(x, y, COLORS["trail"], CELL // 3)
        for x, y in r.plan:
            self.rect(x, y, COLORS["plan"], CELL // 2 - 2, oval=True)

        for cell, left in tr.peds.items():
            if left > 0 and (self.reveal or r.can_see(cell)):
                px, py = self.center(cell)
                shift = (left % 4) * 2 - 3
                for dx, dy in ((-4, shift), (4, -shift)):
                    c.create_oval(px + dx - 3, py + dy - 3, px + dx + 3, py + dy + 3,
                                  fill=COLORS["ped"], outline="")

        for v in tr.vehicles:
            if self.reveal or r.can_see(v["pos"]):
                if v["kind"] == "bus":
                    self.rect(*v["pos"], v["color"], 1)
                    c.create_text(*self.center(v["pos"]), text="B", fill="#000000",
                                  font=("Helvetica", 10, "bold"))
                else:
                    self.rect(*v["pos"], v["color"], 4)

        self.rect(*g.start, COLORS["start"], 2)
        hx, hy = self.center(g.start)
        c.create_text(hx, hy + CELL, text="Home", fill=COLORS["text"], font=("Helvetica", 10, "bold"))
        self.rect(*g.goal, COLORS["goal"], 1)
        sx, sy = self.center(g.goal)
        c.create_text(sx, sy, text="★", fill="#ffffff", font=("Helvetica", 12))
        c.create_text(sx, sy + CELL, text="School", fill=COLORS["text"],
                      font=("Helvetica", 10, "bold"))

        if event_pos:
            ex, ey = self.center(event_pos)
            c.create_oval(ex - 22, ey - 22, ex + 22, ey + 22, outline=COLORS["red"], width=4)

        # The bus
        bx, by = self.center(r.pos)
        rad = (SENSOR_RANGE + 0.5) * CELL
        c.create_oval(bx - rad, by - rad, bx + rad, by + rad, outline=COLORS["sensor"], dash=(4, 4))
        self.rect(*r.pos, COLORS["robot"], 0, outline=COLORS["sensor"], width=2)
        c.create_text(bx, by, text="BUS", fill="#000000", font=("Helvetica", 7, "bold"))
        if r.stop_reason:
            c.create_text(bx, by + CELL, text=STOP_TEXT[r.stop_reason],
                          fill=COLORS["red"], font=("Helvetica", 11, "bold"))

        # Timer above the bus (below it at the very top of the map)
        left = max(0, g.time_left())
        frac = left / g.time_limit
        color = COLORS["green"] if frac > 0.5 else COLORS["plan"] if frac > 0.2 else COLORS["red"]
        ty = by - CELL - 10
        if ty < 12:
            ty = by + CELL + 22
        c.create_rectangle(bx - 24, ty - 10, bx + 24, ty + 10, fill=COLORS["bg"], outline=color)
        c.create_rectangle(bx - 21, ty + 5, bx - 21 + 42 * frac, ty + 8, fill=color, outline="")
        c.create_text(bx, ty - 2, text=str(left), fill=color, font=("Helvetica", 10, "bold"))

        if self.flash:
            text, fcolor = self.flash
            mid = COLS * CELL / 2
            c.create_rectangle(mid - 190, 10, mid + 190, 46, fill=COLORS["bg"], outline=fcolor, width=2)
            c.create_text(mid, 28, text=text, fill=fcolor, font=("Helvetica", 15, "bold"))

        if g.result == "solved":
            status = "Arrived at school"
        elif g.result == "failed":
            status = "Trip failed"
        elif self.paused:
            status = "Paused"
        elif r.stop_reason:
            status = STOP_TEXT[r.stop_reason]
        else:
            status = "Driving"
        self.info.config(text=f"{status}   |   Attempt {g.attempt}/{MAX_ATTEMPTS}   |   "
                              f"Time left {left}   |   Stops {r.stops}   |   "
                              f"Auto {'on' if self.auto else 'off'}")
        self.draw_side()

    # --- drawing the side panel
    def draw_side(self):
        s, b = self.side, self.brain
        s.delete("all")
        title, normal = ("Helvetica", 14, "bold"), ("Helvetica", 11)

        def avg(lst):
            return sum(lst) / len(lst) if lst else 0

        s.create_text(10, 6, text="Learning progress", anchor="nw", fill=COLORS["text"], font=title)
        last = b.records[-50:]
        lines = [
            f"Trips driven: {len(b.history)}",
            f"Last 50: {100 * avg([rec[0] and rec[2] == 0 for rec in last]):.0f}% on time, "
            f"{avg([rec[1] for rec in last]):.1f} stops",
            f"Avg time, first 50: {avg(b.history[:50]):.0f}   last 50: {avg(b.history[-50:]):.0f}",
        ]
        for i, line in enumerate(lines):
            s.create_text(10, 32 + i * 17, text=line, anchor="nw", fill=COLORS["muted"], font=normal)

        top, bottom, left, right = 125, 370, 40, self.CHART_W - 10
        s.create_text(10, 98, text="Ticks per trip", anchor="nw", fill=COLORS["text"], font=title)
        s.create_rectangle(left, top, right, bottom, outline=COLORS["chart_dot"])
        if len(b.history) >= 2:
            data = b.history[-400:]
            high = max(data) * 1.05
            n = len(data)

            def pt(i, v):
                return left + (right - left) * i / (n - 1), bottom - (bottom - top) * v / high

            for i, v in enumerate(data):
                x, y = pt(i, v)
                s.create_oval(x - 1, y - 1, x + 1, y + 1, fill=COLORS["chart_dot"], outline="")
            line = []
            for i in range(n):
                line.extend(pt(i, avg(data[max(0, i - 19):i + 1])))
            s.create_line(*line, fill=COLORS["chart_line"], width=2)
            s.create_text(left - 4, top, text=f"{high:.0f}", anchor="ne", fill=COLORS["muted"], font=normal)
            s.create_text(left - 4, bottom, text="0", anchor="se", fill=COLORS["muted"], font=normal)

        def bar_row(y, label, value, scale, color=None):
            x0 = 175
            length = max(-95, min(95, value * scale))
            color = color or COLORS["green" if value >= 0 else "red"]
            s.create_text(10, y, text=label, anchor="w", fill=COLORS["muted"], font=normal)
            s.create_line(x0, y - 8, x0, y + 8, fill=COLORS["muted"])
            s.create_rectangle(x0, y - 5, x0 + length, y + 5, fill=color, outline="")
            s.create_text(self.CHART_W - 8, y, text=f"{value:.1f}", anchor="e",
                          fill=COLORS["text"], font=normal)

        s.create_text(10, 390, text="Learned wait time (ticks)", anchor="nw",
                      fill=COLORS["text"], font=title)
        bar_row(425, "Red lights", b.tile_cost[LIGHT], 15, COLORS["red"])
        bar_row(449, "Crosswalks", b.tile_cost[CROSS], 15, COLORS["plan"])


if __name__ == "__main__":
    root = tk.Tk()
    root.resizable(False, False)
    app = App(root)
    root.mainloop()
