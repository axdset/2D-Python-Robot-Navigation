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
