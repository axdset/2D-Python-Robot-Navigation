# 2D Python Robot Navigation

A Python/Tkinter simulation for our **TSA 2027 High School Robotics** robot. A robot explores a random 2D maze to find a goal it **can't see at the start**. It only senses a few cells around itself, and walls block its view.

## What it does
- **Random maps** with walls, **mud** (slow) and **traps** (send the robot back to the start).
- **A timer** for each attempt. After 5 failed attempts the robot moves on to a new map.
- **The robot learns as it goes** and saves what it learned to `brain.json`:
  - **Tile danger:** it learns how costly mud and traps are, and plans routes around them.
  - **Where to explore:** it scores unexplored edges ("frontiers") with weights trained by reinforcement learning (REINFORCE / policy gradient), so choices that reach the goal faster become more likely.

## Run it
Needs Python 3 (Tkinter comes with it).
```
python main.py
```

## Controls
| Key | Action |
|---|---|
| R | New random map |
| T | Fast-train on 200 maps (no animation) |
| A | Auto-continue to a new map after each one |
| Space | Pause / resume |
| + / - | Faster / slower |
| F | Show the real map (cheat view) |
| X | Wipe the brain (start learning from scratch) |


# Robot School Bus (`robot-bus/`)

A second simulation: a robot school bus drives itself from home to school, picks up students at three stops, and tries to beat the bell. It knows **where** the stops and school are, but not **how the roads connect**, so it explores and re-plans with A* as it sees more.

## What makes it realistic
- **Real units:** metres, seconds and mph, with real acceleration and braking. The bus slows for turns and never drives faster than it can stop within the road it can see.
- **Traffic:** cars and trucks drive in the right-hand lane and keep a safe gap using the Intelligent Driver Model, a car-following model used in traffic research.
- **Rules of the road:** speed limits, a school zone, green/yellow/red lights, stop signs, yielding on left turns, and stopping for the bus's stop arm.
- **People** look before they cross, then walk at walking speed.
- **Rain** on some trips means less grip, slower driving and shorter sight.
- **Learning:** the bus learns how long lights, stop signs and crosswalks usually hold it up, and plans around that.

It is still a simplified model: the map is made up of approximate roads, and the bus's sensors never make mistakes.

## Run it
```
python robot-bus/main.py
```
Same keys as above, except T trains on 50 trips. If the window is blank on a Mac, the built-in Python is too old; use Python 3.13 from python.org.
