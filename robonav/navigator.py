"""Online navigation: explore with lidar, replan with A* when new obstacles appear."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .planners import astar
from .robot import Lidar, Robot
from .world import GridWorld


@dataclass
class Frame:
    x: float
    y: float
    theta: float
    known: np.ndarray
    path: list
    scan: np.ndarray


@dataclass
class Result:
    reached: bool
    steps: int
    replans: int
    distance: float
    frames: list[Frame] = field(default_factory=list)


def _pure_pursuit(robot: Robot, path, lookahead: float = 1.0) -> tuple[float, float]:
    """Steer towards the first path point at least `lookahead` away."""
    target = path[-1]
    for px, py in path:
        if np.hypot(px + 0.5 - robot.x, py + 0.5 - robot.y) >= lookahead:
            target = (px, py)
            break
    err = np.arctan2(target[1] + 0.5 - robot.y, target[0] + 0.5 - robot.x) - robot.theta
    err = (err + np.pi) % (2 * np.pi) - np.pi
    v = robot.max_v * max(0.15, np.cos(err)) if abs(err) < 1.2 else 0.0
    return v, 3.0 * err


def navigate(world: GridWorld, start, goal, max_steps: int = 4000, dt: float = 0.1,
             record_every: int = 4) -> Result:
    """The robot starts knowing nothing; it believes unseen cells are free (optimistic)
    and replans each time lidar reveals an obstacle on its current path."""
    robot = Robot(start[0] + 0.5, start[1] + 0.5)
    lidar = Lidar()
    known = np.zeros_like(world.grid)  # robot's belief map
    res = Result(False, 0, 0, 0.0)
    path = astar(known, start, goal)
    dist = 0.0

    for step in range(max_steps):
        ranges = lidar.scan(robot, world)
        replan = False
        for a, r in zip(lidar.angles, ranges):
            if r < lidar.max_range:
                hx = int(robot.x + np.cos(robot.theta + a) * r)
                hy = int(robot.y + np.sin(robot.theta + a) * r)
                if known[hy, hx] == 0:
                    known[hy, hx] = 1
                    replan = True  # any new obstacle can change feasible corners
        cell = (int(robot.x), int(robot.y))
        if replan:
            path = astar(known, cell, goal)
            res.replans += 1
        if path is None:
            break
        if cell == goal:
            res.reached = True
            break
        # drop path cells already passed
        if cell in path:
            path = path[path.index(cell):]
        v, w = _pure_pursuit(robot, path)
        px, py = robot.x, robot.y
        if not robot.step(v, w, dt, world):
            robot.step(-0.3, 0.0, dt, world)
        dist += float(np.hypot(robot.x - px, robot.y - py))
        res.steps = step + 1
        if step % record_every == 0:
            res.frames.append(Frame(robot.x, robot.y, robot.theta, known.copy(),
                                    list(path), ranges))
    res.distance = dist
    return res
