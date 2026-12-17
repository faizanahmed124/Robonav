"""Generate the demo assets: navigation GIF and A* vs Q-learning comparison plot."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from robonav import GridWorld, QLearner, astar, navigate

OUT = Path(__file__).parent / "assets"


def path_len(p):
    return sum(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(p, p[1:]))


def make_world(seed: int):
    world = GridWorld.random(seed=seed)
    start, goal = (2, 2), (world.w - 3, world.h - 3)
    if astar(world.grid, start, goal) is None:
        raise SystemExit(f"seed {seed}: no path exists, try another --seed")
    return world, start, goal


def render_gif(world, start, goal, res, path_out):
    fig, ax = plt.subplots(figsize=(7, 5.3))
    ax.set_xlim(0, world.w); ax.set_ylim(world.h, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.imshow(1 - world.grid, cmap="gray", vmin=0, vmax=1, alpha=0.18,
              extent=(0, world.w, world.h, 0))
    known_img = ax.imshow(np.zeros((world.h, world.w)), cmap="Reds", vmin=0, vmax=1,
                          alpha=0.85, extent=(0, world.w, world.h, 0))
    ax.plot(*np.add(goal, .5), "g*", ms=16); ax.plot(*np.add(start, .5), "bs", ms=7)
    (plan,) = ax.plot([], [], "c-", lw=1.5)
    (trail,) = ax.plot([], [], "b-", lw=1, alpha=.6)
    (body,) = ax.plot([], [], "bo", ms=9)
    (head,) = ax.plot([], [], "b-", lw=2)
    rays = ax.plot([], [], color="orange", lw=.4, alpha=.5)[0]
    title = ax.set_title("")
    xs, ys = [], []

    def update(i):
        f = res.frames[i]
        known_img.set_data(f.known)
        plan.set_data([p[0] + .5 for p in f.path], [p[1] + .5 for p in f.path])
        xs.append(f.x); ys.append(f.y)
        trail.set_data(xs, ys); body.set_data([f.x], [f.y])
        head.set_data([f.x, f.x + .7 * np.cos(f.theta)], [f.y, f.y + .7 * np.sin(f.theta)])
        ang = np.linspace(-np.pi, np.pi, len(f.scan), endpoint=False) + f.theta
        rx = np.ravel([[f.x, f.x + r * np.cos(a)] for r, a in zip(f.scan, ang)] )
        ry = np.ravel([[f.y, f.y + r * np.sin(a)] for r, a in zip(f.scan, ang)])
        segs_x, segs_y = [], []
        for k in range(0, len(rx), 2):
            segs_x += [rx[k], rx[k + 1], np.nan]; segs_y += [ry[k], ry[k + 1], np.nan]
        rays.set_data(segs_x, segs_y)
        title.set_text(f"RoboNav: lidar mapping + A* replanning  (frame {i + 1}/{len(res.frames)})")
        return known_img, plan, trail, body, head, rays, title

    frames = range(0, len(res.frames), max(1, len(res.frames) // 120))
    anim = FuncAnimation(fig, update, frames=list(frames), blit=False)
    anim.save(path_out, writer=PillowWriter(fps=15), dpi=70)
    plt.close(fig)


def render_comparison(world, start, goal, episodes, path_out):
    ql = QLearner(world.grid, goal)
    rewards = ql.train(start, episodes=episodes)
    a_path = astar(world.grid, start, goal)
    q_path = ql.greedy_path(start)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    k = max(1, episodes // 100)
    smooth = np.convolve(rewards, np.ones(k) / k, mode="valid")
    axs[0].plot(smooth); axs[0].set_title("Q-learning: reward per episode")
    axs[0].set_xlabel("episode"); axs[0].set_ylabel("total reward (smoothed)")
    for ax, p, name in ((axs[1], a_path, "A*"), (axs[2], q_path, "Q-learning (greedy)")):
        ax.imshow(world.grid, cmap="Greys", alpha=.5)
        if p:
            ax.plot([c[0] for c in p], [c[1] for c in p], "r-", lw=2)
        ax.plot(*start, "bs"); ax.plot(*goal, "g*", ms=14)
        ax.set_title(f"{name}: " + (f"{path_len(p):.1f} cells" if p else "failed"))
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(path_out, dpi=110); plt.close(fig)
    return a_path, q_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=3000)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    world, start, goal = make_world(args.seed)

    res = navigate(world, start, goal)
    opt = path_len(astar(world.grid, start, goal))
    print(f"Navigation: reached={res.reached} steps={res.steps} replans={res.replans} "
          f"distance={res.distance:.1f} (optimal known-map path: {opt:.1f})")
    render_gif(world, start, goal, res, OUT / "navigation.gif")

    a, q = render_comparison(world, start, goal, args.episodes, OUT / "comparison.png")
    print(f"A* length={path_len(a):.1f}  Q-learning length={path_len(q) if q else 'failed'}")
    print(f"Saved assets to {OUT}")
