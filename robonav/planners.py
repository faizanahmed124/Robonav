"""Path planning: A* and a tabular Q-learning agent."""
from __future__ import annotations

import heapq
import math

import numpy as np

Cell = tuple[int, int]
MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def _free(grid: np.ndarray, x: int, y: int) -> bool:
    return 0 <= y < grid.shape[0] and 0 <= x < grid.shape[1] and grid[y, x] == 0


def astar(grid: np.ndarray, start: Cell, goal: Cell) -> list[Cell] | None:
    """8-connected A* with octile heuristic. `grid`: 0 free, 1 blocked."""
    def h(c: Cell) -> float:
        dx, dy = abs(c[0] - goal[0]), abs(c[1] - goal[1])
        return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)

    open_heap = [(h(start), 0.0, start)]
    came: dict[Cell, Cell] = {}
    g = {start: 0.0}
    while open_heap:
        _, gc, cur = heapq.heappop(open_heap)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        if gc > g.get(cur, math.inf):
            continue
        for dx, dy in MOVES:
            nx, ny = cur[0] + dx, cur[1] + dy
            if not _free(grid, nx, ny):
                continue
            if dx and dy and not (_free(grid, cur[0] + dx, cur[1]) and _free(grid, cur[0], cur[1] + dy)):
                continue  # no corner cutting
            ng = gc + (math.sqrt(2) if dx and dy else 1.0)
            if ng < g.get((nx, ny), math.inf):
                g[(nx, ny)] = ng
                came[(nx, ny)] = cur
                heapq.heappush(open_heap, (ng + h((nx, ny)), ng, (nx, ny)))
    return None


class QLearner:
    """Tabular Q-learning on a 4-connected grid. Learns a policy by trial and error."""

    ACTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    def __init__(self, grid: np.ndarray, goal: Cell, alpha=0.5, gamma=0.97, seed=0):
        self.grid, self.goal = grid, goal
        self.alpha, self.gamma = alpha, gamma
        self.q = np.zeros((*grid.shape, 4))
        self.rng = np.random.default_rng(seed)

    def _step(self, s: Cell, a: int) -> tuple[Cell, float, bool]:
        dx, dy = self.ACTIONS[a]
        n = (s[0] + dx, s[1] + dy)
        if not _free(self.grid, *n):
            return s, -5.0, False          # bumped into a wall
        if n == self.goal:
            return n, 100.0, True
        return n, -1.0, False              # step cost encourages short paths

    def train(self, start: Cell, episodes: int = 1500, max_steps: int = 600) -> list[float]:
        """Returns per-episode total reward (the learning curve)."""
        rewards = []
        for ep in range(episodes):
            eps = max(0.05, 1.0 - ep / (episodes * 0.7))
            s, total = start, 0.0
            for _ in range(max_steps):
                if self.rng.random() < eps:
                    a = int(self.rng.integers(4))
                else:
                    qs = self.q[s[1], s[0]]
                    a = int(self.rng.choice(np.flatnonzero(qs == qs.max())))
                n, r, done = self._step(s, a)
                target = r + (0 if done else self.gamma * self.q[n[1], n[0]].max())
                self.q[s[1], s[0], a] += self.alpha * (target - self.q[s[1], s[0], a])
                s, total = n, total + r
                if done:
                    break
            rewards.append(total)
        return rewards

    def greedy_path(self, start: Cell, max_steps: int = 1000) -> list[Cell] | None:
        s, path = start, [start]
        for _ in range(max_steps):
            if s == self.goal:
                return path
            a = int(self.q[s[1], s[0]].argmax())
            n, _, _ = self._step(s, a)
            if n == s:
                return None
            s = n
            path.append(s)
        return None
