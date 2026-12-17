# RoboNav

A 2D mobile-robot simulator where a robot **explores an unknown map using lidar**, builds an occupancy map on the fly, and **replans with A\*** whenever it discovers new obstacles. A **Q-learning** agent is included as a learning-based baseline to compare against classical planning.

No hardware, no ROS, no GPU. Just Python, NumPy and Matplotlib.

![Navigation demo](assets/navigation.gif)

## What's inside

| Module | What it does |
|---|---|
| `robonav/world.py` | Random occupancy-grid environments (seedable) |
| `robonav/robot.py` | Differential-drive (unicycle) kinematics + ray-casting 2D lidar |
| `robonav/planners.py` | 8-connected A\* (octile heuristic, no corner cutting) and tabular Q-learning |
| `robonav/navigator.py` | Online loop: sense → update belief map → replan → pure-pursuit control |
| `run_demo.py` | Generates the GIF and the comparison plot |

## How it works

1. The robot starts with **no knowledge** of the map and assumes unseen cells are free.
2. Every tick, a 72-beam lidar scans the true world; hit points are written into the robot's belief map.
3. When new obstacles appear, A\* replans on the belief map.
4. A pure-pursuit controller turns the path into linear/angular velocity commands for the unicycle model.

## A\* vs Q-learning

![Comparison](assets/comparison.png)

On the default seed, A\* finds the optimal 54.4-cell path instantly, while Q-learning needs about 2,000 training episodes to converge to a 62.0-cell path (4-connected moves, so it can't take diagonals). This shows the trade-off: classical search is exact and needs no training; RL learns from experience and generalises to settings where no model is available.

## Quick start

```bash
git clone https://github.com/<your-username>/robonav.git
cd robonav
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python run_demo.py --seed 3        # writes assets/navigation.gif and assets/comparison.png
pytest                             # run the tests
```

Try different maps with `--seed`, and longer training with `--episodes`.

## Results (seed 3)

| Method | Path length | Notes |
|---|---|---|
| A\* on known map | 54.4 | Optimal, no training |
| Online lidar + A\* replanning | 61.3 | Map unknown at start, 147 replans |
| Q-learning (greedy policy) | 62.0 | ~2,000 training episodes |

## Roadmap

- [ ] Inflate obstacles by robot radius for safer clearance
- [ ] D\* Lite for incremental replanning
- [ ] Deep Q-network / PPO agent using raw lidar as input
- [ ] Dynamic (moving) obstacles
- [ ] Port the controller to a real robot (Raspberry Pi + ultrasonic/lidar)

## License

MIT
# Robonav
