"""Differential-drive robot with a simulated 2D lidar."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .world import GridWorld


@dataclass
class Robot:
    x: float
    y: float
    theta: float = 0.0
    radius: float = 0.3
    max_v: float = 1.2
    max_w: float = 3.0

    def step(self, v: float, w: float, dt: float, world: GridWorld) -> bool:
        """Advance the unicycle model. Returns False if the move was blocked."""
        v = float(np.clip(v, -self.max_v, self.max_v))
        w = float(np.clip(w, -self.max_w, self.max_w))
        nx = self.x + v * np.cos(self.theta) * dt
        ny = self.y + v * np.sin(self.theta) * dt
        self.theta = (self.theta + w * dt + np.pi) % (2 * np.pi) - np.pi
        if world.blocked_at(nx, ny):
            return False
        self.x, self.y = nx, ny
        return True


class Lidar:
    """Casts rays through the true world and returns hit distances."""

    def __init__(self, n_beams: int = 72, max_range: float = 6.0, step: float = 0.1):
        self.angles = np.linspace(-np.pi, np.pi, n_beams, endpoint=False)
        self.max_range = max_range
        self.step = step

    def scan(self, robot: Robot, world: GridWorld) -> np.ndarray:
        ranges = np.full(len(self.angles), float(self.max_range))
        for i, a in enumerate(self.angles):
            ang = robot.theta + a
            dx, dy = np.cos(ang), np.sin(ang)
            d = 0.0
            while d < self.max_range:
                d += self.step
                if world.blocked_at(robot.x + dx * d, robot.y + dy * d):
                    ranges[i] = d
                    break
        return ranges
