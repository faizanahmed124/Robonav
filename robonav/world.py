"""Grid world with obstacles."""
from __future__ import annotations

import numpy as np


class GridWorld:
    """Occupancy grid. 0 = free, 1 = obstacle. Cell size is 1.0 world unit."""

    def __init__(self, grid: np.ndarray):
        self.grid = grid.astype(np.uint8)
        self.h, self.w = self.grid.shape

    @classmethod
    def random(cls, w: int = 40, h: int = 30, density: float = 0.22,
               seed: int | None = None) -> "GridWorld":
        rng = np.random.default_rng(seed)
        grid = (rng.random((h, w)) < density).astype(np.uint8)
        # Chunky obstacles look more like rooms/furniture than salt-and-pepper noise.
        for _ in range(int(w * h * 0.01)):
            x, y = rng.integers(0, w - 4), rng.integers(0, h - 4)
            grid[y:y + rng.integers(2, 5), x:x + rng.integers(2, 5)] = 1
        grid[0, :] = grid[-1, :] = 1
        grid[:, 0] = grid[:, -1] = 1
        grid[1:4, 1:4] = 0            # start corner
        grid[h - 4:h - 1, w - 4:w - 1] = 0  # goal corner
        return cls(grid)

    def is_free(self, x: int, y: int) -> bool:
        return 0 <= x < self.w and 0 <= y < self.h and self.grid[y, x] == 0

    def blocked_at(self, px: float, py: float) -> bool:
        return not self.is_free(int(px), int(py))
