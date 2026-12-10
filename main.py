"""
Robot Explorer - with Machine Learning, traps, mud and a timer
--------------------------------------------------------------
Every new map is random. The robot does NOT know where the goal is and can
only see a few cells around itself (walls block its view).

Tiles:
    Floor  - normal, 1 tick per step
    Wall   - can't walk through, blocks vision
    Mud    - safe but slow (costs extra ticks)
    Trap   - stepping on it sends the robot back to the start and wipes
             its memory of the map for this attempt

Timer:
    Each attempt has a time limit (shown over the robot's head). If it runs
    out, the attempt restarts. After MAX_ATTEMPTS failed attempts the robot
    moves on to a new map.

What the robot LEARNS (and saves to brain.json):
    1. Tile danger: at first it has no idea traps or mud are bad. Every time
       it steps on one it updates its estimate of how much that tile "costs"
       (in lost time). Its route planner then avoids expensive tiles.
    2. Where to explore: when choosing which unexplored edge ("frontier") to
       go to, it scores each with learned weights. Weights are trained with
       reinforcement learning (REINFORCE / policy gradient): choices that led
       to reaching the goal quickly become more likely.

Controls:
    R      - new random map
    T      - fast-train on 200 maps (no animation)
    A      - auto-continue to a new map after each one (keeps learning)
    SPACE  - pause / resume
    + / -  - faster / slower
    F      - show the real map (cheat view)
    X      - wipe the brain (start learning from scratch)
"""

import heapq
import json
import math
import os
import random
import tkinter as tk
from collections import deque

# ---------------- Settings ----------------
COLS, ROWS = 40, 28
CELL = 20
SENSOR_RANGE = 4          # how far the robot can see (in cells)
WALL_DENSITY = 0.42       # starting wall chance before smoothing
TRAP_CHANCE = 0.05        # share of floor cells that become traps
MUD_PATCHES = (3, 6)      # min/max number of mud blobs
MUD_TICKS = 3             # ticks to cross one mud cell (floor = 1)
TIME_FACTOR = 4.0         # time limit = shortest safe route * this + TIME_BONUS
TIME_BONUS = 150
MAX_ATTEMPTS = 5          # failed attempts before moving to a new map
START_DELAY_MS = 40       # time between ticks in the window

LEARNING_RATE = 0.05      # exploration policy learning speed
TILE_LR = 0.35            # tile-danger learning speed
TRAP_PENALTY = 30         # extra cost felt when hitting a trap (on top of lost time)
BRAIN_VERSION = 2
BRAIN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brain.json")

# Tile types (world) - robot memory uses the same values, plus UNKNOWN
FLOOR, WALL, MUD, TRAP = 0, 1, 2, 3
UNKNOWN = -1
PASSABLE = (FLOOR, MUD, TRAP)

DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DIAG = math.hypot(COLS, ROWS)

COLORS = {
    "bg": "#11141b",
    "unknown": "#1b1f2a",
    "floor": "#e9edf3",
    "wall": "#3b4252",
    "mud": "#a1795a",
    "trap": "#eb5757",
    "hidden_wall": "#2a2f3c",
    "hidden_floor": "#262b38",
    "hidden_mud": "#3d3128",
    "hidden_trap": "#5a2a2a",
    "trail": "#a8d1ff",
    "plan": "#ffb454",
    "frontier": "#f2c94c",
    "robot": "#2f80ed",
    "goal": "#27ae60",
    "start": "#9b59b6",
    "sensor": "#5aa9ff",
    "text": "#e9edf3",
    "muted": "#8892a6",
    "chart_dot": "#4a5368",
    "chart_line": "#27ae60",
}


# ---------------- Map generation ----------------
def neighbors(x, y):
    for dx, dy in DIRS:
        nx, ny = x + dx, y + dy
        if 0 <= nx < COLS and 0 <= ny < ROWS:
            yield nx, ny


def bfs(world, start, allowed):
    dist = {start: 0}
    q = deque([start])
    while q:
        cur = q.popleft()
        for n in neighbors(*cur):
            if n not in dist and world[n[1]][n[0]] in allowed:
                dist[n] = dist[cur] + 1
                q.append(n)
    return dist


def shortest_time(world, start, goal):
    """Fastest route avoiding traps (mud is slower). Used to set the timer."""
    best = {start: 0}
    pq = [(0, start)]
    while pq:
        d, cur = heapq.heappop(pq)
        if cur == goal:
            return d
        if d > best[cur]:
            continue
        for n in neighbors(*cur):
            t = world[n[1]][n[0]]
            if t in (FLOOR, MUD):
                nd = d + (MUD_TICKS if t == MUD else 1)
                if nd < best.get(n, 1e9):
                    best[n] = nd
                    heapq.heappush(pq, (nd, n))
    return None


def generate_map():
    """Returns (world, start, goal, time_limit). world[y][x] is a tile type."""
    while True:
        grid = [[random.random() < WALL_DENSITY for _ in range(COLS)] for _ in range(ROWS)]
        for _ in range(4):  # cellular-automata smoothing -> caves
            new = [[False] * COLS for _ in range(ROWS)]
            for y in range(ROWS):
                for x in range(COLS):
                    walls = 0
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            nx, ny = x + dx, y + dy
                            if not (0 <= nx < COLS and 0 <= ny < ROWS) or grid[ny][nx]:
                                walls += 1
                    new[y][x] = walls >= 5 or (grid[y][x] and walls >= 4)
            grid = new
        for _ in range(random.randint(4, 9)):  # straight wall pieces
            x, y = random.randrange(COLS), random.randrange(ROWS)
            horizontal = random.random() < 0.5
            for i in range(random.randint(3, 8)):
                cx, cy = (x + i, y) if horizontal else (x, y + i)
                if 0 <= cx < COLS and 0 <= cy < ROWS:
                    grid[cy][cx] = True
        world = [[WALL if grid[y][x] else FLOOR for x in range(COLS)] for y in range(ROWS)]
        for x in range(COLS):
            world[0][x] = world[ROWS - 1][x] = WALL
        for y in range(ROWS):
            world[y][0] = world[y][COLS - 1] = WALL

        free = [(x, y) for y in range(ROWS) for x in range(COLS) if world[y][x] == FLOOR]
        if not free:
            continue
        start = random.choice(free)
        dist = bfs(world, start, (FLOOR,))
        if len(dist) < COLS * ROWS * 0.35:
            continue
        for y in range(ROWS):  # seal unreachable pockets
            for x in range(COLS):
                if (x, y) not in dist:
                    world[y][x] = WALL
        far = sorted(dist, key=dist.get)[int(len(dist) * 0.7):]
        goal = random.choice(far)

        # Mud blobs
        cells = list(dist)
        for _ in range(random.randint(*MUD_PATCHES)):
            cx, cy = random.choice(cells)
            rad = random.uniform(1.5, 3.5)
            for y in range(max(1, int(cy - rad)), min(ROWS - 1, int(cy + rad) + 1)):
                for x in range(max(1, int(cx - rad)), min(COLS - 1, int(cx + rad) + 1)):
                    if world[y][x] == FLOOR and (x - cx) ** 2 + (y - cy) ** 2 <= rad * rad:
                        world[y][x] = MUD

        # Traps: never on/next to start or goal, and the goal must stay
        # reachable without stepping on a trap
        sx, sy = start
        candidates = [c for c in cells if abs(c[0] - sx) + abs(c[1] - sy) > 2 and c != goal
                      and abs(c[0] - goal[0]) + abs(c[1] - goal[1]) > 1]
        random.shuffle(candidates)
        for c in candidates[:int(len(cells) * TRAP_CHANCE)]:
            old = world[c[1]][c[0]]
            world[c[1]][c[0]] = TRAP
            if goal not in bfs(world, start, (FLOOR, MUD)):
                world[c[1]][c[0]] = old
        world[sy][sx] = FLOOR
        world[goal[1]][goal[0]] = FLOOR

        limit = int(shortest_time(world, start, goal) * TIME_FACTOR + TIME_BONUS)
        return world, start, goal, limit


# ---------------- The learning brain ----------------
FEATURE_NAMES = [
    "distance from me",        # travel cost to the frontier (uses learned tile costs)
    "unknown space nearby",    # how much it would reveal
    "distance from start",     # how far from where the robot began
    "closeness to map edge",   # near the outer border?
    "keeps my direction",      # in the direction I was already heading
]


class Brain:
    def __init__(self):
        self.reset_values()
        self.load()

    def reset_values(self):
        self.w = [0.0] * len(FEATURE_NAMES)
        self.tile_cost = {MUD: 0.0, TRAP: 0.0}   # learned extra cost per tile
        self.history = []        # per map: total ticks used (all attempts)
        self.records = []        # per map: {"solved", "traps", "timeouts"}
        self.baseline = None

    # --- exploration policy (linear softmax) ---
    def probabilities(self, feats):
        scores = [sum(wi * fi for wi, fi in zip(self.w, f)) for f in feats]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        total = sum(exps)
        return [e / total for e in exps]

    def choose(self, feats, explore=True):
        probs = self.probabilities(feats)
        if explore:
            i = random.choices(range(len(feats)), weights=probs)[0]
        else:
            i = max(range(len(feats)), key=lambda k: probs[k])
        mean_f = [sum(p * f[j] for p, f in zip(probs, feats)) for j in range(len(self.w))]
        grad = [feats[i][j] - mean_f[j] for j in range(len(self.w))]
        return i, grad

    def learn_policy(self, decisions, total_ticks):
        """REINFORCE: reward = -1 per tick, so fewer ticks = better choices."""
        for t, grad in decisions:
            ret = -(total_ticks - t) / 100.0
            if self.baseline is None:
                self.baseline = ret
            adv = ret - self.baseline
            self.baseline += 0.02 * (ret - self.baseline)
            for j in range(len(self.w)):
                self.w[j] = max(-20.0, min(20.0, self.w[j] + LEARNING_RATE * adv * grad[j]))

    # --- tile danger ---
    def learn_tile(self, tile, observed_cost):
        self.tile_cost[tile] += TILE_LR * (observed_cost - self.tile_cost[tile])

    def step_cost(self, tile):
        return 1.0 + self.tile_cost.get(tile, 0.0)

    # --- bookkeeping ---
    def record_map(self, ticks, solved, traps, timeouts):
        self.history.append(ticks)
        self.records.append({"solved": solved, "traps": traps, "timeouts": timeouts})

    def save(self):
        try:
            with open(BRAIN_FILE, "w") as fh:
                json.dump({"version": BRAIN_VERSION, "w": self.w,
                           "tile_cost": {str(k): v for k, v in self.tile_cost.items()},
                           "history": self.history[-2000:], "records": self.records[-2000:],
                           "baseline": self.baseline}, fh)
        except OSError:
            pass

    def load(self):
        try:
            with open(BRAIN_FILE) as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return
        if data.get("version") != BRAIN_VERSION or len(data.get("w", [])) != len(self.w):
            return  # old brain format - start fresh
        self.w = data["w"]
        self.tile_cost = {int(k): v for k, v in data.get("tile_cost", {}).items()} or self.tile_cost
        self.history = data.get("history", [])
        self.records = data.get("records", [])
        self.baseline = data.get("baseline")

    def wipe(self):
        self.reset_values()
        self.save()


# ---------------- Robot (one attempt) ----------------
class Robot:
    def __init__(self, start, brain, explore=True):
        self.pos = start
        self.start = start
        self.brain = brain
        self.explore = explore
        self.known = [[UNKNOWN] * COLS for _ in range(ROWS)]
        self.goal_seen = None
        self.trail = [start]
        self.plan = []
        self.target = None
        self.heading = (0, 0)
        self.frontiers = []
        self.decisions = []
        self.ticks = 0
        self.wait = 0              # ticks left stuck in mud

    # --- sensing ---
    def sense(self, world, goal):
        rx, ry = self.pos
        for y in range(max(0, ry - SENSOR_RANGE), min(ROWS, ry + SENSOR_RANGE + 1)):
            for x in range(max(0, rx - SENSOR_RANGE), min(COLS, rx + SENSOR_RANGE + 1)):
                if self.known[y][x] != UNKNOWN:
                    continue
                if (x - rx) ** 2 + (y - ry) ** 2 > SENSOR_RANGE ** 2:
                    continue
                if self._line_of_sight(world, (rx, ry), (x, y)):
                    self.known[y][x] = world[y][x]
                    if (x, y) == goal:
                        self.goal_seen = goal

    @staticmethod
    def _line_of_sight(world, a, b):
        x0, y0 = a
        x1, y1 = b
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        while (x0, y0) != (x1, y1):
            if (x0, y0) != a and world[y0][x0] == WALL:
                return False
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
        return True

    def _is_frontier(self, x, y):
        return self.known[y][x] in PASSABLE and any(
            self.known[ny][nx] == UNKNOWN for nx, ny in neighbors(x, y))

    # --- planning (Dijkstra using LEARNED tile costs) ---
    def _dijkstra(self):
        prev = {self.pos: None}
        dist = {self.pos: 0.0}
        pq = [(0.0, self.pos)]
        while pq:
            d, cur = heapq.heappop(pq)
            if d > dist[cur]:
                continue
            for n in neighbors(*cur):
                t = self.known[n[1]][n[0]]
                if t not in PASSABLE:
                    continue
                nd = d + self.brain.step_cost(t)
                if nd < dist.get(n, 1e18):
                    dist[n] = nd
                    prev[n] = cur
                    heapq.heappush(pq, (nd, n))
        return dist, prev

    @staticmethod
    def _path(prev, target):
        path = []
        cur = target
        while prev[cur] is not None:
            path.append(cur)
            cur = prev[cur]
        return path[::-1]

    def features(self, cell, d):
        x, y = cell
        r = SENSOR_RANGE
        unknown = 0
        for yy in range(max(0, y - r), min(ROWS, y + r + 1)):
            for xx in range(max(0, x - r), min(COLS, x + r + 1)):
                if self.known[yy][xx] == UNKNOWN:
                    unknown += 1
        sx, sy = self.start
        rx, ry = self.pos
        edge = min(x, y, COLS - 1 - x, ROWS - 1 - y) / (min(COLS, ROWS) / 2)
        vx, vy = x - rx, y - ry
        norm = math.hypot(vx, vy) or 1
        align = (vx * self.heading[0] + vy * self.heading[1]) / norm
        return [min(d, 200) / 10.0, unknown / ((2 * r + 1) ** 2),
                math.hypot(x - sx, y - sy) / DIAG, 1 - edge, align]

    def think(self):
        dist, prev = self._dijkstra()
        if self.goal_seen and self.goal_seen in prev:
            self.target = self.goal_seen
            self.frontiers = []
            self.plan = self._path(prev, self.target)
            return
        if self.target == self.goal_seen:
            self.target = None
        self.frontiers = [c for c in dist if c != self.pos and self._is_frontier(*c)
                          and self.known[c[1]][c[0]] != TRAP]
        if not self.frontiers:
            self.plan = []
            return
        if self.target is None or self.target not in dist or not self._is_frontier(*self.target):
            feats = [self.features(c, dist[c]) for c in self.frontiers]
            i, grad = self.brain.choose(feats, explore=self.explore)
            self.target = self.frontiers[i]
            self.decisions.append((self.ticks, grad))
        self.plan = self._path(prev, self.target)

    def needs_new_plan(self):
        if not self.plan:
            return True
        if self.goal_seen and self.target != self.goal_seen:
            return True
        return self.target != self.goal_seen and not self._is_frontier(*self.target)

    def tick(self, world, goal):
        """Advance one tick. Returns 'goal', 'trap', 'stuck' or None."""
        self.ticks += 1
        if self.wait > 0:          # slogging through mud
            self.wait -= 1
            return None
        if self.needs_new_plan():
            if not self.goal_seen and self.plan and not self._is_frontier(*self.target):
                self.target = None
            self.think()
        if not self.plan:
            return "stuck"
        nxt = self.plan.pop(0)
        tile = world[nxt[1]][nxt[0]]
        if tile == WALL:           # safety, should never happen
            self.known[nxt[1]][nxt[0]] = WALL
            self.target, self.plan = None, []
            return None
        self.heading = (nxt[0] - self.pos[0], nxt[1] - self.pos[1])
        self.pos = nxt
        self.trail.append(nxt)
        if tile == TRAP:
            return "trap"
        if tile == MUD:
            self.wait = MUD_TICKS - 1
            self.brain.learn_tile(MUD, MUD_TICKS - 1)
        self.sense(world, goal)
        if nxt == goal:
            return "goal"
        return None


# ---------------- One map (several attempts) ----------------
class Game:
    def __init__(self, brain, explore=True):
        self.brain = brain
        self.explore = explore
        self.world, self.start, self.goal, self.limit = generate_map()
        self.attempt = 1
        self.total_ticks = 0
        self.traps = 0
        self.timeouts = 0
        self.result = None          # "solved" / "failed" when the map is over
        self.last_event = None
        self.last_event_pos = None
        self.new_robot()

    def new_robot(self):
        self.robot = Robot(self.start, self.brain, self.explore)
        self.robot.sense(self.world, self.goal)

    def time_left(self):
        return self.limit - self.robot.ticks

    def tick(self):
        if self.result:
            return None
        r = self.robot
        ev = r.tick(self.world, self.goal)
        self.total_ticks += 1
        if ev is None and r.ticks >= self.limit:
            ev = "timeout"
        self.last_event = ev
        if ev is None:
            return None
        self.last_event_pos = r.pos
        if ev == "goal":
            self.brain.learn_policy(r.decisions, r.ticks)
            self._finish(True)
            return ev
        if ev == "trap":
            self.traps += 1
            # It lost all its progress: cost = time wasted this attempt + penalty
            self.brain.learn_tile(TRAP, r.ticks + TRAP_PENALTY)
        else:  # timeout / stuck
            self.timeouts += 1
        # Failed attempt: score it as "ran out of time, plus however far it
        # still was from the goal" so getting closer still counts as progress
        remaining = bfs(self.world, r.pos, (FLOOR, MUD)).get(self.goal, 100)
        self.brain.learn_policy(r.decisions, max(r.ticks, self.limit) + 4 * remaining)
        if self.attempt >= MAX_ATTEMPTS:
            self._finish(False)
        else:
            self.attempt += 1
            self.new_robot()
        return ev

    def _finish(self, solved):
        self.result = "solved" if solved else "failed"
        self.brain.record_map(self.total_ticks, solved, self.traps, self.timeouts)


def run_game(brain, explore=True):
    """Play one whole map without drawing. Returns the finished Game."""
    g = Game(brain, explore)
    while not g.result:
        g.tick()
    return g


# ---------------- App / drawing ----------------
class App:
    CHART_W = 320

    def __init__(self, root):
        self.root = root
        root.title("Robot Explorer - learning to find the hidden goal")
        root.configure(bg=COLORS["bg"])
        self.brain = Brain()

        self.info = tk.Label(root, font=("Segoe UI", 11), fg=COLORS["text"],
                             bg=COLORS["bg"], anchor="w")
        self.info.pack(fill="x", padx=10, pady=(8, 4))
        body = tk.Frame(root, bg=COLORS["bg"])
        body.pack(padx=10)
        self.canvas = tk.Canvas(body, width=COLS * CELL, height=ROWS * CELL,
                                bg=COLORS["unknown"], highlightthickness=0)
        self.canvas.pack(side="left")
        self.side = tk.Canvas(body, width=self.CHART_W, height=ROWS * CELL,
                              bg=COLORS["bg"], highlightthickness=0)
        self.side.pack(side="left", padx=(10, 0))
        tk.Label(root, text="R new map   T train 200 maps   A auto-continue   SPACE pause   "
                            "+/- speed   F real map   X wipe brain",
                 font=("Segoe UI", 9), fg=COLORS["muted"], bg=COLORS["bg"]).pack(pady=8)

        binds = {
            ("r", "R"): self.reset,
            ("t", "T"): lambda: self.start_training(200),
            ("a", "A"): self.toggle_auto,
            ("space",): self.toggle_pause,
            ("plus", "equal", "KP_Add"): lambda: self.change_speed(0.7),
            ("minus", "KP_Subtract"): lambda: self.change_speed(1.4),
            ("f", "F"): self.toggle_reveal,
            ("x", "X"): self.wipe,
        }
        for keys, fn in binds.items():
            for k in keys:
                root.bind(f"<{k}>", lambda _e, fn=fn: fn())

        self.delay = START_DELAY_MS
        self.paused = False
        self.reveal = False
        self.auto = True
        self.training_left = 0
        self.after_id = None
        self.flash = None           # (text, color) shown briefly after an event
        self.reset()

    # --- controls ---
    def schedule(self, ms, fn):
        if self.after_id:
            self.root.after_cancel(self.after_id)
        self.after_id = self.root.after(ms, fn)

    def reset(self):
        if self.training_left:
            return
        self.game = Game(self.brain, explore=True)
        self.paused = False
        self.flash = None
        self.draw()
        self.schedule(self.delay, self.tick)

    def toggle_pause(self):
        self.paused = not self.paused
        self.draw()

    def toggle_auto(self):
        self.auto = not self.auto
        self.draw()

    def toggle_reveal(self):
        self.reveal = not self.reveal
        self.draw()

    def change_speed(self, factor):
        self.delay = int(min(1000, max(1, self.delay * factor)))
        self.draw()

    def wipe(self):
        self.brain.wipe()
        self.reset()

    def start_training(self, n):
        if self.training_left:
            return
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self.training_left = n
        self.training_total = n
        self.root.after(1, self.train_chunk)

    def train_chunk(self):
        for _ in range(min(3, self.training_left)):
            run_game(self.brain)
            self.training_left -= 1
        self.draw_side()
        done = self.training_total - self.training_left
        self.info.config(text=f"Training... {done}/{self.training_total} maps")
        if self.training_left:
            self.root.after(1, self.train_chunk)
        else:
            self.brain.save()
            self.reset()

    # --- main loop ---
    def tick(self):
        self.after_id = None
        if self.paused:
            self.schedule(self.delay, self.tick)
            return
        self.flash = None
        g = self.game
        ev = g.tick()
        if ev == "goal":
            self.brain.save()
            self.flash = ("GOAL!", COLORS["goal"])
            self.draw()
            if self.auto:
                self.schedule(1200, self.reset)
            return
        if ev in ("trap", "timeout", "stuck"):
            self.flash = {"trap": ("TRAP! Back to start", COLORS["trap"]),
                          "timeout": ("TIME'S UP!", COLORS["plan"]),
                          "stuck": ("Stuck!", COLORS["plan"])}[ev]
            self.draw(event_pos=g.last_event_pos)
            if g.result:   # out of attempts
                self.brain.save()
                if self.auto:
                    self.schedule(1500, self.reset)
                return
            self.schedule(max(700, self.delay), self.tick)
            return
        self.draw()
        self.schedule(self.delay, self.tick)

    # --- drawing ---
    def rect(self, x, y, color, inset=0, oval=False):
        x0, y0 = x * CELL + inset, y * CELL + inset
        x1, y1 = (x + 1) * CELL - inset, (y + 1) * CELL - inset
        make = self.canvas.create_oval if oval else self.canvas.create_rectangle
        make(x0, y0, x1, y1, fill=color, outline="")

    def trap_mark(self, x, y, color="white"):
        p = CELL * 0.3
        x0, y0, x1, y1 = x * CELL + p, y * CELL + p, (x + 1) * CELL - p, (y + 1) * CELL - p
        self.canvas.create_line(x0, y0, x1, y1, fill=color, width=2)
        self.canvas.create_line(x0, y1, x1, y0, fill=color, width=2)

    def draw(self, event_pos=None):
        c = self.canvas
        c.delete("all")
        g = self.game
        r = g.robot
        known_colors = {FLOOR: COLORS["floor"], WALL: COLORS["wall"],
                        MUD: COLORS["mud"], TRAP: COLORS["trap"]}
        hidden_colors = {FLOOR: COLORS["hidden_floor"], WALL: COLORS["hidden_wall"],
                         MUD: COLORS["hidden_mud"], TRAP: COLORS["hidden_trap"]}

        for y in range(ROWS):
            for x in range(COLS):
                k = r.known[y][x]
                if k != UNKNOWN:
                    self.rect(x, y, known_colors[k])
                    if k == TRAP:
                        self.trap_mark(x, y)
                elif self.reveal:
                    self.rect(x, y, hidden_colors[g.world[y][x]])

        for (x, y) in r.frontiers:
            self.rect(x, y, COLORS["frontier"], inset=CELL // 2 - 2)
        for (x, y) in r.trail:
            self.rect(x, y, COLORS["trail"], inset=CELL // 3)
        for (x, y) in r.plan:
            self.rect(x, y, COLORS["plan"], inset=CELL // 2 - 2, oval=True)
        if r.target and r.target != r.goal_seen:
            tx, ty = r.target
            c.create_rectangle(tx * CELL + 1, ty * CELL + 1, (tx + 1) * CELL - 1,
                               (ty + 1) * CELL - 1, outline=COLORS["plan"], width=2)

        self.rect(*g.start, COLORS["start"], inset=4)
        if r.goal_seen or self.reveal or g.result == "solved":
            self.rect(*g.goal, COLORS["goal"], inset=2)
            gx, gy = g.goal
            c.create_text(gx * CELL + CELL / 2, gy * CELL + CELL / 2, text="★",
                          fill="white", font=("Segoe UI", int(CELL * 0.5), "bold"))

        # Where the trap / timeout happened (robot is already back at start)
        if event_pos and self.flash:
            ex, ey = event_pos
            ecx, ecy = ex * CELL + CELL / 2, ey * CELL + CELL / 2
            c.create_oval(ecx - CELL, ecy - CELL, ecx + CELL, ecy + CELL,
                          outline=self.flash[1], width=3)

        rx, ry = r.pos
        cx, cy = rx * CELL + CELL / 2, ry * CELL + CELL / 2
        rad = SENSOR_RANGE * CELL + CELL / 2
        c.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, outline=COLORS["sensor"], dash=(3, 4))
        self.rect(rx, ry, COLORS["robot"], inset=3, oval=True)
        if r.wait > 0:   # in mud
            c.create_text(cx, cy, text="~", fill="white", font=("Segoe UI", 10, "bold"))

        # Timer over the robot's head
        left = max(0, g.time_left())
        frac = left / g.limit
        tcol = COLORS["goal"] if frac > 0.5 else COLORS["plan"] if frac > 0.2 else COLORS["trap"]
        ty = cy - CELL * 1.05
        if ty < 10:
            ty = cy + CELL * 1.05
        bw = CELL * 1.4
        c.create_rectangle(cx - bw / 2 - 2, ty - 9, cx + bw / 2 + 2, ty + 9,
                           fill="#11141b", outline=tcol)
        c.create_rectangle(cx - bw / 2, ty + 5, cx - bw / 2 + bw * frac, ty + 7, fill=tcol, outline="")
        c.create_text(cx, ty - 2, text=str(left), fill=tcol, font=("Segoe UI", 8, "bold"))

        if self.flash:
            text, col = self.flash
            c.create_rectangle(COLS * CELL / 2 - 130, 12, COLS * CELL / 2 + 130, 48,
                               fill="#11141b", outline=col, width=2)
            c.create_text(COLS * CELL / 2, 30, text=text, fill=col, font=("Segoe UI", 14, "bold"))

        if g.result == "solved":
            status = f"GOAL FOUND on attempt {g.attempt}!"
        elif g.result == "failed":
            status = f"Failed this map after {MAX_ATTEMPTS} attempts"
        elif self.paused:
            status = "Paused"
        elif r.goal_seen:
            status = "Goal spotted - heading there"
        else:
            status = "Exploring - goal location unknown"
        self.info.config(text=f"{status}   |  attempt {g.attempt}/{MAX_ATTEMPTS}   "
                              f"time left: {left}/{g.limit}   traps hit: {g.traps}   "
                              f"speed: {self.delay} ms   auto: {'on' if self.auto else 'off'}")
        self.draw_side()

    def draw_side(self):
        s = self.side
        s.delete("all")
        W = self.CHART_W
        b = self.brain
        h = b.history
        f_title = ("Segoe UI", 11, "bold")
        f_txt = ("Segoe UI", 9)

        def avg(lst):
            return sum(lst) / len(lst) if lst else 0

        s.create_text(0, 6, text="Learning progress", anchor="nw", fill=COLORS["text"], font=f_title)
        recent = b.records[-50:]
        lines = [f"Maps played: {len(h)}"]
        if recent:
            lines.append(f"Last 50 maps:  solved {100 * avg([r['solved'] for r in recent]):.0f}%   "
                         f"traps/map {avg([r['traps'] for r in recent]):.2f}")
            lines.append(f"Avg time per map: first 50 = {avg(h[:50]):.0f},  last 50 = {avg(h[-50:]):.0f}")
        for i, line in enumerate(lines):
            s.create_text(0, 28 + i * 17, text=line, anchor="nw", fill=COLORS["muted"], font=f_txt)

        # Chart: total ticks per map (dots) + moving average (line). Lower = better.
        top, bottom, left = 104, 250, 30
        s.create_text(0, top - 15, text="Time used per map (lower = smarter)",
                      anchor="nw", fill=COLORS["text"], font=f_txt)
        s.create_rectangle(left, top, W - 4, bottom, outline=COLORS["chart_dot"])
        if len(h) >= 2:
            data = h[-400:]
            ymax = max(data) * 1.05
            n = len(data)

            def pt(i, v):
                return (left + (W - 4 - left) * i / (n - 1), bottom - (bottom - top) * v / ymax)

            for i, v in enumerate(data):
                x, y = pt(i, v)
                s.create_oval(x - 1, y - 1, x + 1, y + 1, fill=COLORS["chart_dot"], outline="")
            line = []
            for i in range(n):
                line.extend(pt(i, avg(data[max(0, i - 19): i + 1])))
            s.create_line(*line, fill=COLORS["chart_line"], width=2)
            s.create_text(left - 4, top, text=f"{ymax:.0f}", anchor="ne", fill=COLORS["muted"], font=f_txt)
            s.create_text(left - 4, bottom, text="0", anchor="se", fill=COLORS["muted"], font=f_txt)

        def bar_row(y, name, value, scale, fmt, color=None):
            s.create_text(0, y, text=name, anchor="nw", fill=COLORS["muted"], font=f_txt)
            mid = 175
            bar = max(-95, min(95, value * scale))
            col = color or ("#27ae60" if value >= 0 else "#eb5757")
            s.create_line(mid, y + 2, mid, y + 14, fill=COLORS["chart_dot"])
            s.create_rectangle(mid, y + 4, mid + bar, y + 12, fill=col, outline="")
            s.create_text(W - 4, y, text=fmt.format(value), anchor="ne", fill=COLORS["muted"], font=f_txt)

        y = 266
        s.create_text(0, y, text="Learned tile danger (extra cost)", anchor="nw",
                      fill=COLORS["text"], font=f_title)
        y += 24
        bar_row(y, "Mud", b.tile_cost[MUD], 6, "{:.1f}", COLORS["mud"])
        y += 20
        bar_row(y, "Trap", b.tile_cost[TRAP], 1, "{:.0f}", COLORS["trap"])

        y += 32
        s.create_text(0, y, text="Exploring habits (weights)", anchor="nw",
                      fill=COLORS["text"], font=f_title)
        y += 24
        for name, wv in zip(FEATURE_NAMES, b.w):
            bar_row(y, name, wv, 7, "{:+.2f}")
            y += 20
        s.create_text(0, y + 4, text="green = likes it, red = avoids it",
                      anchor="nw", fill=COLORS["muted"], font=f_txt)


if __name__ == "__main__":
    root = tk.Tk()
    root.resizable(False, False)
    App(root)
    root.mainloop()
