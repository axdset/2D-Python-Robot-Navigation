"""
ROBOT SCHOOL BUS
================
A robot school bus drives itself from home to school, picking up students.

It starts each attempt knowing only WHERE the bus stops and the school are,
not how the roads connect. It sees about 75 metres around itself, remembers
what it sees, and re-plans the fastest route with A* as it learns more.

Everything uses real units: metres, seconds and miles per hour.

Bus:      real acceleration and braking, slows for turns, never drives faster
          than it can stop within the road it can see
Roads:    two lanes, speed limits, a 20 mph school zone
Lights:   green, yellow, red. Quiet corners have stop signs instead
Traffic:  cars and trucks keep a safe gap, yield on left turns, and stop
          when the bus has its stop arm out
People:   look before they cross, then walk across at walking speed
Weather:  on rainy days everyone brakes sooner and the bus sees less
Learning: the bus learns how long lights, stop signs and crosswalks usually
          take, and saves that to brain.json next to this file

Keys:
  R  new trip            SPACE  pause / resume
  T  train 50 trips      A      auto-start the next trip on / off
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
CELL = 24                     # pixels per grid cell
CELL_M = 15.0                 # metres per grid cell
SCALE = CELL / CELL_M         # pixels per metre
DT = 0.2                      # seconds of simulated time per tick
MPH = 0.44704                 # 1 mph in metres per second

SENSOR_RANGE = 5              # cells the bus can see (75 m) on a clear day
RAIN_SENSOR_RANGE = 4         # ...and in the rain (60 m)
RAIN_CHANCE = 0.25
RAIN_GRIP = 0.7               # wet roads: less grip for speeding up and braking
RAIN_SPEED = 0.85             # and everyone drives a bit slower
LOOKAHEAD = 90.0              # metres of road each driver thinks about

LIGHT_GREEN, LIGHT_YELLOW, LIGHT_ALL_RED = 18.0, 3.5, 2.0    # seconds
LIGHT_CYCLE = 2 * (LIGHT_GREEN + LIGHT_YELLOW + LIGHT_ALL_RED)

PED_EVERY = 45.0              # average seconds between people at a crosswalk
CROSSING_M = 9.0              # how far they walk
EXTRA_CROSSWALKS = 5          # random crosswalks added to the fixed ones

NUM_CARS, NUM_TRUCKS = 12, 2
SCHOOL_ZONE_MPH = 20
SCHOOL_ZONE_CELLS = 5
STOP_LINE_M = 9.0             # stop lines are at least this far from a corner's middle
LANE_M = 2.6                  # how far right of the centre line to drive
TURN_GRIP = 2.0               # sideways m/s^2 that still feels comfortable
HARD_BRAKE = 6.0              # the most anyone can brake, in m/s^2

DOOR_TIME = 5.0               # seconds to open and close the doors
BOARD_TIME = (2.5, 4.5)       # seconds for each student to climb on
STUDENTS = (1, 5)             # how many wait at each stop
U_TURN_TIME = 20.0

START_CLOCK = 7 * 3600 + 25 * 60    # trips start at 7:25 AM
TIME_FACTOR = 2.0             # time limit = best time * TIME_FACTOR + TIME_BONUS
TIME_BONUS = 120
MAX_ATTEMPTS = 5
SPEEDS = [2, 4, 8, 16, 32]    # how many times faster than real life
TRAIN_TRIPS = 50

TILE_LR = 0.25                # learning rate
BRAIN_VERSION = 5
BRAIN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brain.json")

# length (m), acceleration, comfortable braking (m/s^2), seconds of gap to keep
VEHICLES = {
    "robot": (11.0, 1.0, 1.4, 2.0),
    "car": (4.6, 1.9, 2.2, 1.4),
    "truck": (9.0, 1.0, 1.7, 1.9),
}

# -------------------------------------------------- tile types, directions
ROAD, WALL, LIGHT, CROSS, STOP = 0, 1, 2, 3, 4
UNKNOWN = -1                  # only used in the bus's own memory

DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

COLORS = {
    "bg": "#15171c",
    "unknown": "#1c1f26",
    "road": "#4b4f58",
    "wall": "#7fa36b",
    "house": "#b98b6a",
    "tree": "#5d8a4c",
    "line": "#f0c93a",
    "hidden_road": "#343842",
    "hidden_wall": "#22252d",
    "red": "#eb5757",
    "yellow": "#f2c94c",
    "green": "#27ae60",
    "plan": "#ff9f43",
    "robot": "#ffc82c",
    "truck": "#e8e8e8",
    "ped": "#ff5fa2",
    "goal": "#27ae60",
    "start": "#9b51e0",
    "stop": "#2f80ed",
    "sensor": "#2f80ed",
    "text": "#f2f2f2",
    "muted": "#9aa0ab",
    "chart_dot": "#5b6270",
    "chart_line": "#27ae60",
}
CAR_COLORS = ["#2d9cdb", "#bb6bd9", "#6fcf97", "#e0567a", "#56ccf2", "#ffffff", "#20242c"]

# --------------------------------------------------------------- the roads
# East is right, north is up.
# To change a road, edit its corner points here.
HOME = (35, 11)
SCHOOL = (3, 15)
BUS_STOPS = [(32, 14), (24, 15), (8, 19)]        # picked up in this order

ROADS = [                     # (name, corner points, speed limit in mph)
    ("Home St", [(35, 11), (35, 14), (28, 14)], 25),
    ("Highway", [(37, 2), (28, 14), (20, 26)], 45),
    ("North Rd", [(12, 2), (20, 8), (31, 10), (37, 18)], 35),
    ("Middle St", [(28, 14), (20, 15)], 25),
    ("Center St", [(20, 12), (20, 19), (16, 26)], 25),
    ("South Pike", [(3, 20), (12, 19), (24, 20), (36, 25)], 35),
    ("West St", [(2, 6), (12, 7), (20, 8)], 25),
    ("Hill St", [(12, 7), (16, 12), (20, 12)], 25),
    ("Cross Rd", [(12, 7), (12, 19)], 25),
    ("Short Rd", [(3, 12), (12, 13)], 25),
    ("School Rd", [(6, 2), (3, 12), (3, 25)], 25),
]
LIGHT_ROAD_MPH = 35           # corners on roads this fast get a traffic light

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


def project(p, a, b):
    """The point on the straight line a-b that is closest to p."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    return a[0] + t * dx, a[1] + t * dy


def turn_angle(a, b):
    """Degrees from direction a to direction b. Right is +, left is -."""
    return math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))


class Junction:
    """A corner where roads meet, with a traffic light or stop signs."""

    def __init__(self, cells, kind):
        self.cells = cells
        self.kind = kind                 # LIGHT or STOP
        self.phase = {}                  # (cell before, first cell) -> 0 or 1
        self.setback = {}                # (cell before, first cell) -> metres to stop line
        self.offset = random.uniform(0, LIGHT_CYCLE)
        self.inside = {}                 # vehicle -> has it reached the middle yet?
        self.waiting = {}                # vehicle -> when it stopped at the sign

    def color(self, approach, t):
        """The light that someone arriving from this road sees."""
        half = LIGHT_CYCLE / 2
        t = (t + self.offset - self.phase.get(approach, 0) * half) % LIGHT_CYCLE
        if t < LIGHT_GREEN:
            return "green"
        return "yellow" if t < LIGHT_GREEN + LIGHT_YELLOW else "red"


class World:
    """One trip's map. Roads are fixed; crosswalks, timing and weather vary."""

    def __init__(self):
        self.grid = [[WALL] * COLS for _ in range(ROWS)]
        self.links = {}                  # cell -> the cells its road leads to
        self.limit = {}                  # (cell, cell) -> speed limit in m/s
        self.points = {}                 # cell -> exact spot on the road, in cells
        self.clashes = {}                # remembers which routes cross each other
        self.rain = random.random() < RAIN_CHANCE
        self.grip = RAIN_GRIP if self.rain else 1.0
        self.pace = RAIN_SPEED if self.rain else 1.0
        self.sensor_range = RAIN_SENSOR_RANGE if self.rain else SENSOR_RANGE
        self._build_roads()
        self.edges = [c for c in self.links if len(self.links[c]) == 1 and c != HOME]
        self.driveway = self._home_street()
        self._build_junctions()
        self._build_crosswalks()

    # --- measuring
    def point(self, cell):
        return self.points.get(cell, cell)

    def length(self, a, b):
        (ax, ay), (bx, by) = self.point(a), self.point(b)
        return max(1.0, math.hypot(bx - ax, by - ay) * CELL_M)

    def direction(self, a, b):
        (ax, ay), (bx, by) = self.point(a), self.point(b)
        return bx - ax, by - ay

    def lane_spot(self, before, cell, after):
        """Where the right-hand lane passes this cell, in metres."""
        x, y = self.point(cell)
        ways = []
        for a, b in ((before, cell), (cell, after)):
            dx, dy = self.direction(a, b)
            size = math.hypot(dx, dy)
            if size:
                ways.append((dx / size, dy / size))
        dx, dy = sum(way[0] for way in ways), sum(way[1] for way in ways)
        size = math.hypot(dx, dy)
        if size < 0.3:                   # doubling back
            (dx, dy), size = ways[0], 1.0
        # On a bend the lane line is a bit further from the corner point.
        out = LANE_M * min(1.4, len(ways) / size)
        return x * CELL_M - dy / size * out, y * CELL_M + dx / size * out

    def lane_line(self, cells):
        """Spots about 1.5 m apart along the lane through these cells."""
        ends = [cells[0]] + list(cells) + [cells[-1]]
        spots = [self.lane_spot(*ends[i:i + 3]) for i in range(len(cells))]
        line = []
        for (ax, ay), (bx, by) in zip(spots, spots[1:]):
            n = max(1, int(math.hypot(bx - ax, by - ay) / 1.5))
            line += [(ax + (bx - ax) * i / n, ay + (by - ay) * i / n) for i in range(n)]
        return line + [spots[-1]]

    def crossing(self, one, two):
        """Would vehicles on these two routes hit each other?"""
        key = (one, two) if one < two else (two, one)
        if key not in self.clashes:
            other = self.lane_line(two)
            self.clashes[key] = any(math.hypot(x - ox, y - oy) < 2.9
                                    for x, y in self.lane_line(one) for ox, oy in other)
        return self.clashes[key]

    def tile(self, cell):
        return self.grid[cell[1]][cell[0]]

    # --- building
    def _build_roads(self):
        spots = {}
        for _name, pts, mph in ROADS:
            for a, b in zip(pts, pts[1:]):
                cells = staircase(a, b)
                for c in cells:
                    self.grid[c[1]][c[0]] = ROAD
                    self.links.setdefault(c, set())
                    spots.setdefault(c, []).append(project(c, a, b))
                for c, d in zip(cells, cells[1:]):
                    self.links[c].add(d)
                    self.links[d].add(c)
                    for edge in ((c, d), (d, c)):
                        self.limit[edge] = max(self.limit.get(edge, 0), mph * MPH)
        for c, ps in spots.items():
            self.points[c] = (sum(p[0] for p in ps) / len(ps), sum(p[1] for p in ps) / len(ps))
        # School zone
        zone = {SCHOOL}
        for _ in range(SCHOOL_ZONE_CELLS):
            zone |= {n for c in zone for n in self.links[c]}
        self.zone = zone
        for (a, b) in self.limit:
            if a in zone and b in zone:
                self.limit[a, b] = min(self.limit[a, b], SCHOOL_ZONE_MPH * MPH)

    def _home_street(self):
        """The dead end the bus starts on. Other cars don't drive in there."""
        cells, cell = {HOME}, HOME
        while True:
            ahead = [n for n in self.links[cell] if n not in cells]
            if len(ahead) != 1 or len(self.links[ahead[0]]) > 2:
                return cells
            cell = ahead[0]
            cells.add(cell)

    def _build_junctions(self):
        middle = {c for c, ls in self.links.items() if len(ls) >= 3}
        # Corners that nearly touch work as one junction.
        for c in list(middle):
            for n in self.links[c]:
                if n not in middle and any(m in middle and m != c for m in self.links[n]):
                    middle.add(n)
        self.junctions = []
        self.junction_at = {}
        for cell in sorted(middle):
            if cell in self.junction_at:
                continue
            cells, queue = {cell}, deque([cell])
            while queue:
                for n in self.links[queue.popleft()]:
                    if n in middle and n not in cells:
                        cells.add(n)
                        queue.append(n)
            fast = any(self.limit[c, n] >= LIGHT_ROAD_MPH * MPH for c in cells for n in self.links[c])
            j = Junction(cells, LIGHT if fast else STOP)
            self.junctions.append(j)
            first = None
            for c in sorted(cells):
                self.junction_at[c] = j
                self.grid[c[1]][c[0]] = j.kind
                for n in sorted(self.links[c]):
                    if n in cells:
                        continue
                    way = self.direction(self._further(n, c), c)
                    first = first or way
                    diff = abs(turn_angle(first, way)) % 180
                    j.phase[n, c] = 0 if min(diff, 180 - diff) < 45 else 1
                    j.setback[n, c] = self._stop_line(n, c)

    def _stop_line(self, before, cell):
        """How far back to stop so that crossing traffic has room."""
        mine = [cell, before]
        while len(mine) < 6 and len(self.links[mine[-1]]) == 2:
            mine.append(self._further(mine[-1], mine[-2]))
        cx, cy = self.point(cell)
        others = [(a, b) for a in self.links for b in self.links[a]
                  if a < b and not (a in mine and b in mine)
                  and math.hypot(self.point(a)[0] - cx, self.point(a)[1] - cy) < 4]
        dist = 0.0
        for a, b in zip(mine, mine[1:]):
            size = self.length(a, b)
            (ax, ay), (bx, by) = self.point(a), self.point(b)
            for i in range(int(size) + 1):
                here = dist + i
                p = (ax + (bx - ax) * i / size, ay + (by - ay) * i / size)
                near = min(math.hypot(p[0] - q[0], p[1] - q[1]) * CELL_M for q in
                           (project(p, self.point(c), self.point(d)) for c, d in others
                            if self.point(c) != self.point(d)))
                if here >= STOP_LINE_M and near >= 7.5:
                    return here
            dist += size
        return min(dist, 20.0)

    def _further(self, cell, came_from):
        """One more step along the road, away from came_from."""
        for n in sorted(self.links[cell]):
            if n != came_from:
                return n
        return cell

    def _build_crosswalks(self):
        special = [HOME, SCHOOL] + BUS_STOPS

        def usable(c):
            return (self.tile(c) == ROAD and len(self.links[c]) == 2
                    and not any(n in self.junction_at for n in self.links[c])
                    and all(abs(c[0] - s[0]) + abs(c[1] - s[1]) >= 2 for s in special))

        spots = [c for c in self.links if usable(c)]
        random.shuffle(spots)
        self.crosswalks = [c for c in FIXED_CROSSWALKS if usable(c)]
        most = len(self.crosswalks) + EXTRA_CROSSWALKS
        for c in spots:
            if len(self.crosswalks) >= most:
                break
            if all(abs(c[0] - o[0]) + abs(c[1] - o[1]) >= 4 for o in self.crosswalks):
                self.crosswalks.append(c)
        for x, y in self.crosswalks:
            self.grid[y][x] = CROSS


# Average extra wait in seconds. Only used to set a fair time limit.
AVG_WAIT = {LIGHT: (LIGHT_CYCLE - LIGHT_GREEN) ** 2 / (2 * LIGHT_CYCLE), STOP: 5, CROSS: 2}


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
        for n in world.links[cell]:
            new = time + world.length(cell, n) / (world.limit[cell, n] * world.pace)
            if world.tile(n) != world.tile(cell):
                new += AVG_WAIT.get(world.tile(n), 0)
            if new < best.get(n, math.inf):
                best[n] = new
                heapq.heappush(pq, (new, n))
    return None


# ---------------------------------------------------------------- vehicles
class Vehicle:
    """Anything with wheels. It follows self.path, a list of cells.

    The front bumper is self.d metres past path[0], heading for path[1].
    """

    def __init__(self, kind, path, d, color, world):
        self.kind = kind
        self.world = world
        self.length, accel, brake, self.gap_time = VEHICLES[kind]
        self.accel, self.brake = accel * world.grip, brake * world.grip
        self.path = path
        self.d = d
        self.behind = []                 # cells it already passed, for its back end
        self.v = 0.0                     # speed in m/s
        self.color = color
        # People don't all drive the same speed.
        self.style = 1.0 if kind == "robot" else random.uniform(0.88, 1.1)
        self.reason = None               # why it is slowing down
        self.waited = 0.0
        self.hard_brakes = 0
        self.route = ()                  # its cells through the corner it's in
        self.sharp = False               # is it making a tight turn there?

    def front(self):
        return (self.path[0], self.path[1]), self.d

    def rear(self):
        """Which piece of road the back bumper is on, and how far along."""
        d, b = self.d - self.length, self.path[0]
        if d >= 0 or not self.behind:
            return (self.path[0], self.path[1]), max(0.0, d)
        for a in reversed(self.behind):
            d += self.world.length(a, b)
            if d >= 0:
                return (a, b), d
            b = a
        return (self.behind[0], self.path[0] if len(self.behind) == 1 else self.behind[1]), 0.0

    def spot(self, back):
        """The exact point in the lane, back metres behind the front bumper."""
        w = self.world
        cells = self.behind + self.path
        i, d = len(self.behind), self.d - back
        while d < 0 and i > 0:
            i -= 1
            d += w.length(cells[i], cells[i + 1])
        ends = [cells[0]] + cells + [cells[-1]]
        ax, ay = w.lane_spot(*ends[i:i + 3])
        bx, by = w.lane_spot(*ends[i + 1:i + 4])
        f = d / w.length(cells[i], cells[i + 1])
        return ax + (bx - ax) * f, ay + (by - ay) * f

    def ahead(self):
        """[(cell, metres until the front bumper gets there)] along the path."""
        out, dist = [], -self.d
        for a, b in zip(self.path, self.path[1:]):
            dist += self.world.length(a, b)
            out.append((b, dist))
            if dist > LOOKAHEAD:
                break
        return out

    def stopping_distance(self):
        return self.v ** 2 / (2 * self.brake)

    def turn_speed(self, i):
        """How fast it can comfortably take the bend at path[i]."""
        full = self.behind[-2:] + self.path
        k = i + len(full) - len(self.path)
        a, b, c = full[max(0, k - 2)], full[k], full[min(len(full) - 1, k + 2)]
        angle = abs(turn_angle(self.world.direction(a, b), self.world.direction(b, c)))
        if angle < 15:
            return math.inf
        radius = 8 / math.tan(math.radians(min(angle, 150)) / 2)
        return math.sqrt(TURN_GRIP * self.world.grip * radius)

    def drive(self, traffic):
        """Pick a speed for this tick, then roll forward. True if a cell was passed."""
        w = self.world
        ahead = self.ahead()
        edge = (self.path[0], self.path[1])
        wanted = w.limit.get(edge, 25 * MPH) * w.pace * self.style

        # 1. Hold the speed limit while keeping a safe gap (the "Intelligent
        #    Driver Model", which traffic engineers use in real simulators).
        acc = 1 - (self.v / wanted) ** 4
        self.reason = None
        gap, lead = traffic.leader(self, ahead)
        if lead:
            closing = self.v * (self.v - lead.v) / (2 * math.sqrt(self.accel * self.brake))
            space = 2.5 + max(0.0, self.v * self.gap_time / math.sqrt(w.grip) + closing)
            push = (space / max(gap, 0.1)) ** 2
            acc -= push
            if push > 0.6:
                self.reason = "vehicle"
        speed = self.v + max(-HARD_BRAKE * w.grip, min(self.accel, acc * self.accel)) * DT

        # 2. Slow down in time for everything else on the road ahead.
        for dist, target, why in self.slow_points(ahead, traffic, gap, lead):
            room = max(0.0, dist - self.v * DT)
            limit = math.sqrt(target ** 2 + 2 * self.brake * 0.9 * room)
            if limit < speed:
                speed = limit
                if why:
                    self.reason = why
        slowest = self.v - HARD_BRAKE * w.grip * DT
        new = max(0.0, slowest, speed)
        if self.v - new > 3.5 * DT:
            self.hard_brakes += 1
        self.v = new
        return self.roll(self.v * DT)

    def slow_points(self, ahead, traffic, gap, lead):
        """Everything to slow down for: (metres away, speed there, reason)."""
        w = self.world
        out = []
        for i, (cell, dist) in enumerate(ahead):
            out.append((dist, self.turn_speed(i + 1), None))
            if i + 2 < len(self.path):
                nxt = w.limit.get((cell, self.path[i + 2]))
                if nxt:
                    out.append((dist, nxt * w.pace * self.style, None))
            if self.sees(cell):
                if cell in traffic.people and traffic.people[cell] and dist > 0:
                    out.append((dist - 5, 0, "ped"))
            if cell == traffic.stop_arm and self.kind != "robot" and dist > 4:
                out.append((dist - 5, 0, "arm"))
        why = traffic.junction_check(self, ahead, gap, lead)
        if why:
            out.append(why)
        return out

    def sees(self, cell):
        return True

    def roll(self, metres):
        self.d += metres
        passed = False
        while len(self.path) > 2 and self.d >= self.world.length(self.path[0], self.path[1]):
            self.d -= self.world.length(self.path[0], self.path[1])
            self.behind = (self.behind + [self.path.pop(0)])[-14:]
            passed = True
        if len(self.path) == 2:
            self.d = min(self.d, self.world.length(self.path[0], self.path[1]))
        return passed


# ----------------------------------------------------------------- traffic
class Traffic:
    """Everything that moves, plus who gets to go first."""

    def __init__(self, world):
        self.world = world
        self.t = 0.0
        self.people = {c: None for c in world.crosswalks}   # metres walked, or None
        self.pace = {c: 1.3 for c in world.crosswalks}
        self.side = {c: 1 for c in world.crosswalks}
        self.want = {c: False for c in world.crosswalks}
        self.stop_arm = None             # the cell where the bus has its arm out
        self.vehicles = []
        self.fronts, self.rears = {}, {}
        roads = [e for e in world.limit if not (set(e) & world.driveway)
                 and e[0] not in world.junction_at and e[1] not in world.junction_at
                 and abs(e[0][0] - HOME[0]) + abs(e[0][1] - HOME[1]) > 5]
        random.shuffle(roads)
        used = set()
        for kind in ["truck"] * NUM_TRUCKS + ["car"] * NUM_CARS:
            while roads:
                a, b = roads.pop()
                if a not in used and b not in used:
                    used |= {a, b} | world.links[a] | world.links[b]
                    self.add(kind, [a, b])
                    break

    def add(self, kind, path):
        color = COLORS["truck"] if kind == "truck" else random.choice(CAR_COLORS)
        v = Vehicle(kind, path, 0.0, color, self.world)
        self.extend(v)
        self.vehicles.append(v)

    def extend(self, v):
        """Pick random turns until the driver has enough road ahead."""
        w = self.world
        dist = sum(w.length(a, b) for a, b in zip(v.path, v.path[1:]))
        while dist < LOOKAHEAD + 30:
            a, b = v.path[-2], v.path[-1]
            options = [n for n in w.links[b] if n != a and n not in w.driveway]
            if not options:
                return                   # the edge of the map
            way = w.direction(v.path[-3] if len(v.path) > 2 else a, b)
            weights = [3 if abs(turn_angle(way, w.direction(b, n))) < 40 else 1 for n in options]
            n = random.choices(options, weights)[0]
            dist += w.length(b, n)
            v.path.append(n)

    def remove(self, v):
        if v in self.vehicles:
            self.vehicles.remove(v)
        for j in self.world.junctions:
            j.inside.pop(v, None)
            j.waiting.pop(v, None)

    def index(self):
        """Note which vehicles are on which piece of road."""
        self.fronts, self.rears = {}, {}
        for v in self.vehicles:
            edge, d = v.front()
            self.fronts.setdefault(edge, []).append((d, v))
            edge, d = v.rear()
            self.rears.setdefault(edge, []).append((d, v))

    def leader(self, me, ahead):
        """The gap to the vehicle in front, and that vehicle."""
        a, start = me.path[0], -me.d
        for b, dist in ahead:
            best = None
            if me.sees(b):
                for d, v in self.rears.get((a, b), ()):
                    gap = start + d
                    if v is not me and (gap > 0 or v.front()[1] > me.d) \
                            and (best is None or gap < best[0]):
                        best = (gap, v)
                for d, v in self.fronts.get((a, b), ()):
                    gap = start + d - v.length
                    if v is not me and start + d > 0 and (best is None or gap < best[0]):
                        best = (gap, v)
                # Someone turning off here: wait until their back end is clear.
                for n in self.world.links[b]:
                    for d, v in self.rears.get((b, n), ()):
                        if v is not me and d < 6 and n not in me.path and dist + d > 0 \
                                and (best is None or dist + d < best[0]):
                            best = (dist + d, v)
            if best:
                return best
            a, start = b, dist
        return math.inf, None

    # --- who goes first at a corner
    def junction_check(self, me, ahead, gap, lead):
        """Where to stop for the next corner, or None if it's our turn."""
        w = self.world
        entry = None
        before = me.path[0]
        for i, (cell, dist) in enumerate(ahead):
            j = w.junction_at.get(cell)
            if j and before not in j.cells and me not in j.inside:
                entry = i
                break
            before = cell
        if entry is None or not me.sees(cell):
            return None
        line = dist - j.setback[before, cell]
        brake_room = me.stopping_distance() + 0.5 * me.v + 1.0

        # Which way are we turning?
        k = entry + 1
        while k + 1 < len(me.path) and me.path[k] in j.cells:
            k += 1
        way_in = w.direction(me.path[max(0, entry - 1)], cell)
        way_out = w.direction(me.path[k - 1], me.path[min(k + 1, len(me.path) - 1)])
        angle = turn_angle(way_in, way_out)
        left = angle < -35

        why = None
        if j.kind == LIGHT:
            color = j.color((before, cell), self.t)
            if color != "green":
                why = "red"
        else:
            if line < 1.5 and me.v < 0.4:
                j.waiting.setdefault(me, self.t)
            if me not in j.waiting:
                why = "sign"
            else:
                mine = j.waiting[me]
                if self.t - mine < 1.0:
                    why = "sign"         # a full stop, then look both ways
                elif self.t - mine < 10 and any(t < mine for v, t in j.waiting.items() if v is not me):
                    why = "yield"
        if not why:
            route = tuple(me.path[entry:k + 2])
            for v in j.inside:
                # Same road in? Just follow them, unless they swing right back past
                # us. From another road, our lanes must not cross.
                if v.sharp if v.route[0] == before else w.crossing(route, v.route):
                    why = "yield"
        if not why and left and j.kind == LIGHT and me.waited < 25 and self.oncoming(me, j, (before, cell)):
            why = "yield"
        if not why and lead and lead.v < 2 and k <= len(ahead):
            out_at = ahead[k - 1][1]
            if out_at + me.length > gap > line - 1:
                why = "vehicle"          # never block the corner
        if why:
            return max(0.0, line), 0, why
        if line <= brake_room:
            j.inside[me] = False         # past the point of no return: go
            j.waiting.pop(me, None)
            me.route, me.sharp = route, abs(angle) > 85
        return None

    def oncoming(self, me, j, my_way):
        """Is someone coming the other way, too close to turn left in front of?"""
        phase = j.phase.get(my_way, 0)
        for v in self.vehicles:
            if v is me or v.v < 1:
                continue
            before = v.path[0]
            for cell, dist in v.ahead():
                if dist > 45:
                    break
                if cell in j.cells and before not in j.cells:
                    if before != my_way[0] and j.phase.get((before, cell), 0) == phase:
                        return True
                    break
                before = cell
        return False

    # --- one tick
    def step(self):
        self.t += DT
        w = self.world
        for v in list(self.vehicles):
            if v.kind == "robot":
                continue
            v.drive(self)
            v.waited = v.waited + DT if v.v < 0.5 else 0.0
            self.extend(v)
            if len(v.path) == 2 and v.path[1] in w.edges and v.d >= w.length(*v.path) - 1:
                self.remove(v)           # drove off the map...
        self.clear_junctions()
        self.index()
        self.arrivals()                  # ...and someone new drives on
        self.walk()

    def clear_junctions(self):
        for j in self.world.junctions:
            for v in list(j.inside):
                if v.path[0] in j.cells:
                    j.inside[v] = True
                elif j.inside[v]:
                    (a, b), d = v.rear()
                    if b not in j.cells and (a not in j.cells or d > 5):
                        del j.inside[v]

    def arrivals(self):
        w = self.world
        for kind, most in (("car", NUM_CARS), ("truck", NUM_TRUCKS)):
            if sum(v.kind == kind for v in self.vehicles) >= most or random.random() > 0.1:
                continue
            a = random.choice(w.edges)
            b = next(iter(w.links[a]))
            c = w._further(b, a)
            if not any(self.rears.get(e) or self.fronts.get(e) for e in ((a, b), (b, c))):
                self.add(kind, [a, b])
                self.vehicles[-1].v = 5.0
                self.index()

    def walk(self):
        for c, walked in self.people.items():
            if walked is not None:
                walked += self.pace[c] * DT
                self.people[c] = walked if walked < CROSSING_M else None
                continue
            if random.random() < DT / PED_EVERY:
                self.want[c] = True
            if self.want[c] and self.safe_to_cross(c):
                self.want[c] = False
                self.people[c] = 0.01
                self.pace[c] = random.uniform(1.1, 1.6)
                self.side[c] = random.choice((-1, 1))

    def safe_to_cross(self, cell):
        """People look both ways: can everyone coming still stop in time?"""
        for v in self.vehicles:
            for c, dist in v.ahead():
                if dist > 60:
                    break
                if c == cell and dist < v.stopping_distance() + v.v + 6:
                    return False
            back = v.length - v.d
            for c in [v.path[0]] + v.behind[::-1]:
                if back < -4:
                    break
                if c == cell:
                    return False
                i = v.behind.index(c) if c in v.behind else len(v.behind)
                if i == 0:
                    break
                back -= self.world.length(v.behind[i - 1], c)
        return True


# ------------------------------------------------------------------- brain
class Brain:
    """What the bus learns. Kept between trips in brain.json."""

    def __init__(self):
        self.reset_values()
        self.load()

    def reset_values(self):
        self.tile_cost = {LIGHT: 0.0, STOP: 0.0, CROSS: 0.0}   # learned wait, seconds
        self.history = []                           # total seconds per trip
        self.records = []                           # [solved, stops, timeouts]

    def learn_tile(self, tile, waited):
        self.tile_cost[tile] += TILE_LR * (waited - self.tile_cost[tile])

    def record_map(self, seconds, solved, stops, timeouts):
        self.history.append(round(seconds, 1))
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
        self.tile_cost.update({int(k): v for k, v in data.get("tile_cost", {}).items()})
        self.history = data.get("history", [])
        self.records = data.get("records", [])

    def wipe(self):
        self.reset_values()
        self.save()


# --------------------------------------------------------------- robot bus
class Robot(Vehicle):
    """The bus for one attempt. Its map memory starts blank every time."""

    def __init__(self, world, brain):
        first = next(iter(world.links[HOME]))
        super().__init__("robot", [HOME, first], 0.0, COLORS["robot"], world)
        self.brain = brain
        self.known = [[UNKNOWN] * COLS for _ in range(ROWS)]
        self.map_version = 0             # goes up whenever it sees something new
        self.trail = [HOME]
        self.targets = BUS_STOPS + [SCHOOL]
        self.students = 0
        self.waiting_kids = {s: random.randint(*STUDENTS) for s in BUS_STOPS}
        self.seconds = 0.0
        self.distance = 0.0
        self.stops = 0
        self.stopped = False
        self.busy = 0.0                  # seconds left loading or turning around
        self.job = None                  # "boarding" or "turning"
        self.sense()
        self.think()

    # --- seeing
    def cell(self):
        half = self.world.length(self.path[0], self.path[1]) / 2
        return self.path[1] if self.d > half else self.path[0]

    def sense(self):
        """Look around. True if the bus saw anything new."""
        x, y = self.cell()
        far, new = self.world.sensor_range, False
        for cy in range(max(0, y - far), min(ROWS, y + far + 1)):
            for cx in range(max(0, x - far), min(COLS, x + far + 1)):
                if self.known[cy][cx] != UNKNOWN or (cx - x) ** 2 + (cy - y) ** 2 > far ** 2:
                    continue
                if self._line_of_sight((x, y), (cx, cy)):
                    self.known[cy][cx] = self.world.grid[cy][cx]
                    new = True
        self.map_version += new
        return new

    def knows(self, cell):
        return self.known[cell[1]][cell[0]] != UNKNOWN

    def sees(self, cell):
        x, y = self.cell()
        far = self.world.sensor_range
        return self.knows(cell) and (cell[0] - x) ** 2 + (cell[1] - y) ** 2 <= far ** 2

    def _line_of_sight(self, a, b):
        """Bresenham's line: False if a building is in the way."""
        (x, y), (x1, y1) = a, b
        dx, dy = abs(x1 - x), -abs(y1 - y)
        sx = 1 if x < x1 else -1
        sy = 1 if y < y1 else -1
        err = dx + dy
        while (x, y) != (x1, y1):
            if (x, y) != a and self.world.grid[y][x] == WALL:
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
    def _can_go(self, a, b):
        """Unseen cells might be road. Seen cells show where the road goes."""
        for c, other in ((a, b), (b, a)):
            if self.knows(c) and other not in self.world.links.get(c, ()):
                return False
        return True

    def _step_time(self, a, b):
        """How many seconds the bus thinks it takes to drive from a to b."""
        w = self.world
        if not (self.knows(a) and self.knows(b)):
            return CELL_M / (30 * MPH)   # a guess: an open 30 mph road
        time = w.length(a, b) / (w.limit[a, b] * w.pace)
        tile = w.tile(b)
        if tile != w.tile(a):
            time += self.brain.tile_cost.get(tile, 0.0)
        return time

    def think(self):
        """A*: the fastest route to the next stop, using what the bus knows."""
        # Too late to change our mind about road we can't stop before.
        keep = 1
        for i, (cell, dist) in enumerate(self.ahead()):
            j = self.world.junction_at.get(cell)
            if dist <= self.stopping_distance() + 5 or (j and self in j.inside):
                keep = i + 1
        keep = min(keep, len(self.path) - 1)
        fixed = self.path[:keep + 1]
        goal = self.targets[0]
        if goal in fixed[1:]:
            self.path = fixed[:fixed.index(goal, 1) + 1]
            return True
        start, back = fixed[-1], fixed[-2]
        top = 45 * MPH

        def guess(c):
            return math.hypot(c[0] - goal[0], c[1] - goal[1]) * CELL_M / top

        prev, best = {}, {start: 0.0}
        pq = [(guess(start), 0.0, start)]
        while pq:
            _f, t, cell = heapq.heappop(pq)
            if cell == goal:
                break
            if t > best[cell]:
                continue
            for n in neighbors(*cell):
                if not self._can_go(cell, n):
                    continue
                new = t + self._step_time(cell, n)
                if cell == start and n == back:
                    new += U_TURN_TIME + 10     # turning a bus around is slow
                if new < best.get(n, math.inf):
                    best[n] = new
                    prev[n] = cell
                    heapq.heappush(pq, (new + guess(n), new, n))
        if goal not in best:
            return False
        route, cell = [], goal
        while cell != start:
            route.append(cell)
            cell = prev[cell]
        self.path = fixed + route[::-1]
        return True

    # --- driving
    def u_turn_at(self):
        """Index of the cell where the path doubles back, or None."""
        for i in range(1, len(self.path) - 1):
            if self.path[i - 1] == self.path[i + 1]:
                return i
        return None

    def slow_points(self, ahead, traffic, gap, lead):
        out = super().slow_points(ahead, traffic, gap, lead)
        turn = self.u_turn_at()
        for i, (cell, dist) in enumerate(ahead):
            if not self.knows(cell):
                out.append((dist - 6, 0, None))         # only drive on road we can see
                break
            if cell == self.targets[0] or i + 1 == turn:
                out.append((dist, 0, None))
                break
        return out

    def tick(self, traffic):
        """One tick. Returns "goal", "stuck" or None."""
        self.seconds += DT
        if self.busy > 0:
            self.busy -= DT
            if self.busy <= 0:
                return self.finish_job(traffic)
            return None

        old = self.path[0]
        old_v = self.v
        passed = self.drive(traffic)
        self.distance += self.v * DT
        if self.v < 0.5:
            self.waited += DT
            if not self.stopped and old_v >= 0.5:
                self.stops += 1
                self.stopped = True
        elif self.v > 2:
            self.stopped = False
        if passed:
            new = self.path[0]
            self.trail.append(new)
            tile = self.world.tile(new)
            if tile in self.brain.tile_cost and tile != self.world.tile(old):
                self.brain.learn_tile(tile, self.waited)
                self.waited = 0.0

        left = self.world.length(self.path[0], self.path[1]) - self.d
        if self.v < 0.5 and left < 1.0:
            if self.path[1] == self.targets[0]:
                return self.arrive(traffic)
            if self.u_turn_at() == 1:
                traffic.stop_arm = self.path[1]
                self.job, self.busy, self.v = "turning", U_TURN_TIME, 0.0
                return None
        if (self.sense() or passed) and not self.think():
            return "stuck"
        return None

    def arrive(self, traffic):
        self.v = 0.0
        self.waited = 0.0
        here = self.targets[0]
        if here == SCHOOL:
            return "goal"
        self.job = "boarding"
        self.busy = DOOR_TIME + sum(random.uniform(*BOARD_TIME) for _ in range(self.waiting_kids[here]))
        traffic.stop_arm = here
        return None

    def finish_job(self, traffic):
        w = self.world
        if self.job == "turning":
            a, b = self.path[0], self.path[1]
            others = traffic.fronts.get((b, a), []) + traffic.rears.get((b, a), [])
            if any(v is not self for _d, v in others):
                self.busy = DT           # wait for that lane to empty
                return None
            self.path.pop(0)
            self.behind, self.d = [], 0.0
        else:
            here = self.targets.pop(0)
            self.students += self.waiting_kids.pop(here)
            # Step onto the stop's cell, then plan the way to the next one.
            a = self.path[0]
            self.behind = (self.behind + [a])[-14:]
            on = [n for n in w.links[here] if n != a]
            self.path = [here, on[0] if on else a]
            self.trail.append(here)
            self.d = 0.0
        traffic.stop_arm = None
        self.job = None
        self.sense()
        return None if self.think() else "stuck"


# ---------------------------------------------------------------- one trip
class Game:
    """One trip: the same map and traffic for up to MAX_ATTEMPTS attempts."""

    def __init__(self, brain):
        self.brain = brain
        self.world = World()
        self.traffic = Traffic(self.world)
        self.time_limit = self.fair_time()
        self.attempt = 1
        self.total_seconds = 0.0
        self.total_stops = 0
        self.timeouts = 0
        self.result = None                        # "solved" or "failed"
        self.robot = self.new_robot()

    def fair_time(self):
        places = [HOME] + BUS_STOPS + [SCHOOL]
        drive = sum(shortest_time(self.world, a, b) for a, b in zip(places, places[1:]))
        load = len(BUS_STOPS) * (DOOR_TIME + sum(BOARD_TIME) / 2 * sum(STUDENTS) / 2)
        return int((drive + load) * TIME_FACTOR + TIME_BONUS)

    def new_robot(self):
        r = Robot(self.world, self.brain)
        self.traffic.vehicles.append(r)
        self.traffic.stop_arm = None
        self.traffic.index()
        return r

    def time_left(self):
        return self.time_limit - self.robot.seconds

    def tick(self):
        if self.result:
            return None
        r = self.robot
        self.traffic.step()
        ev = r.tick(self.traffic)
        self.total_seconds += DT
        if ev is None and self.time_left() <= 0:
            ev = "timeout"
        if ev is None:
            return None
        self.total_stops += r.stops
        if ev == "goal":
            self._finish(True)
            return ev
        self.timeouts += 1
        if self.attempt >= MAX_ATTEMPTS:
            self._finish(False)
        else:
            self.attempt += 1
            self.traffic.remove(r)
            self.robot = self.new_robot()
        return ev

    def _finish(self, solved):
        self.result = "solved" if solved else "failed"
        self.brain.record_map(self.total_seconds, solved, self.total_stops, self.timeouts)


def run_game(brain):
    """Play a whole trip as fast as possible, with no drawing."""
    game = Game(brain)
    while game.result is None:
        game.tick()
    return game


# ------------------------------------------------------------------ window
REASON_TEXT = {"red": "Red light", "sign": "Stop sign", "yield": "Waiting for our turn",
               "ped": "People crossing", "vehicle": "Traffic ahead"}


def clock(seconds):
    s = int(START_CLOCK + seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d} AM"


class App:
    CHART_W = 300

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
                 text=f"R new trip   SPACE pause   T train {TRAIN_TRIPS}   A auto   "
                      "F full map   X wipe brain   + faster   - slower"
                 ).pack(fill="x", padx=10, pady=(4, 8))

        binds = {
            "<r>": self.reset,
            "<space>": self.toggle_pause,
            "<a>": self.toggle_auto,
            "<f>": self.toggle_reveal,
            "<x>": self.wipe,
            "<t>": lambda: self.start_training(TRAIN_TRIPS),
            "<plus>": lambda: self.change_speed(1),
            "<equal>": lambda: self.change_speed(1),
            "<minus>": lambda: self.change_speed(-1),
        }
        for key, fn in binds.items():
            root.bind(key, lambda _e, fn=fn: fn())

        self.speed = 1                            # position in SPEEDS
        self.paused = False
        self.reveal = False                       # the F "cheat" view
        self.auto = True
        self.training = 0                         # trips left to train
        self.train_total = 0
        self.timer = None
        self.flash = None                         # (text, color)
        self.map_drawn = None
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
        self.draw_side()
        self.schedule(50, self.tick)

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

    def change_speed(self, step):
        self.speed = max(0, min(len(SPEEDS) - 1, self.speed + step))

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
        """One trip at a time, so the window stays responsive."""
        self.timer = None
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
        # Draw about 20 times a second; at higher speeds, simulate more per picture.
        pace = SPEEDS[self.speed]
        ticks = max(1, round(pace * 0.05 / DT))
        ev = None
        for _ in range(ticks):
            ev = self.game.tick()
            if ev:
                break
        if ev:
            solved, failed = self.game.result == "solved", self.game.result == "failed"
            if solved:
                self.flash = (f"ARRIVED WITH {self.game.robot.students} STUDENTS!", COLORS["green"])
            else:
                text = "LATE FOR SCHOOL!" if ev == "timeout" else "NO ROUTE FOUND!"
                self.flash = (text + (" Trip failed." if failed else " Trying again..."), COLORS["red"])
            self.draw()
            self.draw_side()
            if solved or failed:
                self.brain.save()
                if self.auto:
                    self.schedule(2000, self.reset)
            else:
                self.schedule(900, self.tick)
            return
        self.draw()
        self.schedule(ticks * DT * 1000 / pace, self.tick)

    # --- drawing helpers
    def px(self, p):
        """A spot on the map (in cells) -> pixels."""
        return (p[0] + 0.5) * CELL, (p[1] + 0.5) * CELL

    def center(self, cell):
        return self.px(self.game.world.point(cell))

    def sideways(self, cell):
        """The direction across the road at this cell, one unit long."""
        ends = sorted(self.game.world.links[cell])
        dx, dy = self.game.world.direction(ends[0], ends[-1])
        size = math.hypot(dx, dy) or 1
        return -dy / size, dx / size

    def on_road(self, edge, d):
        w = self.game.world
        (ax, ay), (bx, by) = self.center(edge[0]), self.center(edge[1])
        f = min(1.0, d / w.length(*edge))
        return ax + (bx - ax) * f, ay + (by - ay) * f

    def label(self, x, y, text, color="#ffffff", size=10):
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            self.canvas.create_text(x + dx, y + dy, text=text, fill="#15171c",
                                    font=("Helvetica", size, "bold"), tags="live")
        self.canvas.create_text(x, y, text=text, fill=color,
                                font=("Helvetica", size, "bold"), tags="live")

    # --- drawing the map (only when the bus has seen something new)
    def draw_map(self):
        c, g, w = self.canvas, self.game, self.game.world
        r = g.robot
        c.delete("all")
        for y in range(ROWS):
            for x in range(COLS):
                known = r.known[y][x] != UNKNOWN
                if not known and not self.reveal:
                    continue
                x0, y0 = x * CELL, y * CELL
                c.create_rectangle(x0, y0, x0 + CELL, y0 + CELL, outline="",
                                   fill=COLORS["wall" if known else "hidden_wall"])
                spots = [w.points[x + dx, y + dy] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                         if (x + dx, y + dy) in w.points]
                crowded = any(math.hypot(px - x, py - y) < 0.85 for px, py in spots)
                sign = any(abs(x - bx) + abs(y - by) < 2 for bx, by in BUS_STOPS + [HOME, SCHOOL])
                if known and not crowded and not sign:
                    pick = (x * 7 + y * 13) % 5
                    if pick < 2:
                        c.create_rectangle(x0 + 4, y0 + 5, x0 + 20, y0 + 19,
                                           fill=COLORS["house"], outline="#8a6248")
                        c.create_line(x0 + 4, y0 + 12, x0 + 20, y0 + 12, fill="#8a6248")
                    elif pick < 4:
                        c.create_oval(x0 + 5, y0 + 5, x0 + 19, y0 + 19, fill=COLORS["tree"], outline="")
        pieces = []
        for a in w.links:
            for b in w.links[a]:
                known = r.knows(a) or r.knows(b)
                if a < b and (known or self.reveal):
                    pieces.append((a, b, known))
        for a, b, known in sorted(pieces, key=lambda p: p[2]):
            width = 20 if w.limit[a, b] > 40 * MPH else 16
            c.create_line(*self.center(a), *self.center(b), width=width, capstyle="round",
                          fill=COLORS["road" if known else "hidden_road"])
        for a, b, known in pieces:
            if known and a not in w.junction_at and b not in w.junction_at:
                c.create_line(*self.center(a), *self.center(b), fill=COLORS["line"], dash=(4, 4))
        for cell in w.crosswalks:
            if r.knows(cell) or self.reveal:
                (x, y), (sx, sy) = self.center(cell), self.sideways(cell)
                for i in range(-2, 3):           # stripes point along the road
                    mx, my = x + sx * i * 3.4, y + sy * i * 3.4
                    c.create_line(mx - sy * 4, my + sx * 4, mx + sy * 4, my - sx * 4,
                                  fill="#ffffff", width=2)
        if self.reveal:
            for name, way, mph in ROADS:
                i = (len(way) - 1) // 2
                (ax, ay), (bx, by) = self.px(way[i]), self.px(way[i + 1])
                c.create_text((ax + bx) / 2, (ay + by) / 2 - 16, text=f"{name} ({mph})",
                              fill=COLORS["text"], font=("Helvetica", 10, "bold"))

    # --- drawing everything that moves
    def draw_vehicle(self, v):
        def pixels(p):
            return p[0] * SCALE + CELL / 2, p[1] * SCALE + CELL / 2

        long, half = v.length * SCALE, 2.0 if v.kind == "car" else 2.6
        (x1, y1), (x0, y0) = pixels(v.spot(0)), pixels(v.spot(v.length))
        dx, dy = x1 - x0, y1 - y0
        size = math.hypot(dx, dy)
        dx, dy = dx / size, dy / size
        rx, ry = -dy, dx                          # the driver's right-hand side
        x0, y0 = x1 - dx * long, y1 - dy * long

        def corner(x, y, s):
            return x + rx * half * s, y + ry * half * s

        robot = v.kind == "robot"
        self.canvas.create_polygon(*corner(x1, y1, 1), *corner(x1, y1, -1), *corner(x0, y0, -1),
                                   *corner(x0, y0, 1), fill=v.color, tags="live",
                                   outline="#000000", width=1)
        wx, wy = x1 - dx * 2.5, y1 - dy * 2.5     # windshield
        self.canvas.create_line(*corner(wx, wy, 0.7), *corner(wx, wy, -0.7), fill="#203040",
                                width=2, tags="live")
        if v.reason and v.v < 12:                 # brake lights
            for s in (-0.8, 0.8):
                x, y = corner(x0, y0, s)
                self.canvas.create_oval(x - 1.5, y - 1.5, x + 1.5, y + 1.5, fill="#ff2020",
                                        outline="", tags="live")
        if robot and v.job:                       # stop arm and flashing lights
            x, y = corner(x1 - dx * 5, y1 - dy * 5, -2.4)
            self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=COLORS["red"],
                                    outline="#ffffff", tags="live")

    def draw(self):
        c, g, w = self.canvas, self.game, self.game.world
        r, tr = g.robot, g.traffic
        state = (id(r), r.map_version, self.reveal)
        if state != self.map_drawn:
            self.draw_map()
            self.map_drawn = state
        c.delete("live")

        route = [self.center(p) for p in r.path[1:]]
        if len(route) > 1:
            c.create_line(*[v for p in route for v in p], fill=COLORS["plan"], width=2,
                          dash=(2, 5), tags="live")

        def visible(cell):
            return self.reveal or r.sees(cell)

        for j in w.junctions:
            for (before, cell) in j.phase:
                if not (self.reveal or r.knows(cell)):
                    continue
                (ax, ay), (bx, by) = self.center(before), self.center(cell)
                size = math.hypot(bx - ax, by - ay) or 1
                dx, dy = (bx - ax) / size, (by - ay) / size
                x, y = bx - dx * 11 - dy * 12, by - dy * 11 + dx * 12
                if j.kind == LIGHT:
                    # The bus only knows a light's color while it can see it.
                    color = COLORS[j.color((before, cell), tr.t)] if visible(cell) else COLORS["muted"]
                    c.create_oval(x - 4, y - 4, x + 4, y + 4, fill=color, outline="#000000", tags="live")
                else:
                    pts = [v for k in range(8) for v in (x + 5 * math.cos(math.pi * (k + .5) / 4),
                                                         y + 5 * math.sin(math.pi * (k + .5) / 4))]
                    c.create_polygon(*pts, fill="#c62828", outline="#ffffff", tags="live")

        for cell, walked in tr.people.items():
            if walked is not None and visible(cell):
                (x, y), (sx, sy) = self.center(cell), self.sideways(cell)
                along = (walked - CROSSING_M / 2) * SCALE * tr.side[cell]
                for off in (-3, 3):
                    px, py = x + sx * along - sy * off, y + sy * along + sx * off
                    c.create_oval(px - 2.5, py - 2.5, px + 2.5, py + 2.5, fill=COLORS["ped"],
                                  outline="#000000", tags="live")

        for stop, kids in r.waiting_kids.items():
            (x, y), (sx, sy) = self.center(stop), self.sideways(stop)
            if sy > 0:
                sx, sy = -sx, -sy
            x, y = x + sx * 15, y + sy * 15
            c.create_rectangle(x - 5, y - 5, x + 5, y + 5, fill=COLORS["stop"], outline="#ffffff", tags="live")
            self.label(x, y - 12, f"{kids} waiting", size=9)
        x, y = self.center(HOME)
        c.create_oval(x - 6, y - 6, x + 6, y + 6, fill=COLORS["start"], outline="#ffffff", tags="live")
        self.label(x, y - 14, "Home")
        x, y = self.center(SCHOOL)
        c.create_rectangle(x - 34, y - 9, x - 12, y + 9, fill=COLORS["goal"], outline="#ffffff", tags="live")
        c.create_text(x - 23, y, text="★", fill="#ffffff", font=("Helvetica", 12), tags="live")
        self.label(x - 14, y + 18, "School")

        for v in tr.vehicles:
            if v is not r and (self.reveal or visible(v.path[0]) or visible(v.path[1])):
                self.draw_vehicle(v)

        bx, by = self.on_road(*r.front())
        rad = (w.sensor_range + 0.5) * CELL
        c.create_oval(bx - rad, by - rad, bx + rad, by + rad, outline=COLORS["sensor"],
                      dash=(4, 4), tags="live")
        self.draw_vehicle(r)
        self.label(bx, by + 26, f"{r.v / MPH:.0f} mph")

        if self.flash:
            text, color = self.flash
            mid = COLS * CELL / 2
            c.create_rectangle(mid - 210, 10, mid + 210, 46, fill=COLORS["bg"], outline=color,
                               width=2, tags="live")
            c.create_text(mid, 28, text=text, fill=color, font=("Helvetica", 15, "bold"), tags="live")

        if g.result:
            status = "Arrived at school" if g.result == "solved" else "Trip failed"
        elif self.paused:
            status = "Paused"
        elif r.job == "boarding":
            status = "Students getting on"
        elif r.job == "turning":
            status = "Turning around"
        else:
            status = REASON_TEXT.get(r.reason, "Driving")
        self.info.config(
            text=f"{clock(r.seconds)}  (late after {clock(g.time_limit)[:-6]})   |   {status}   |   "
                 f"Students {r.students}   |   {r.distance / 1609.34:.2f} miles   |   "
                 f"{'Rain' if w.rain else 'Clear'}   |   Attempt {g.attempt}/{MAX_ATTEMPTS}   |   "
                 f"{SPEEDS[self.speed]}x speed   |   Auto {'on' if self.auto else 'off'}")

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
        s.create_text(10, 98, text="Seconds per trip", anchor="nw", fill=COLORS["text"], font=title)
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

        s.create_text(10, 390, text="Learned wait time (seconds)", anchor="nw",
                      fill=COLORS["text"], font=title)
        bar_row(425, "Red lights", b.tile_cost[LIGHT], 3, COLORS["red"])
        bar_row(449, "Stop signs", b.tile_cost[STOP], 3, COLORS["yellow"])
        bar_row(473, "Crosswalks", b.tile_cost[CROSS], 3, COLORS["plan"])


if __name__ == "__main__":
    root = tk.Tk()
    root.resizable(False, False)
    app = App(root)
    root.mainloop()
