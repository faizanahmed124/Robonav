import numpy as np

from robonav import GridWorld, Lidar, QLearner, Robot, astar, navigate


def open_world(w=12, h=12):
    g = np.zeros((h, w), dtype=np.uint8)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 1
    return GridWorld(g)


def test_astar_straight_line():
    p = astar(open_world().grid, (1, 1), (8, 1))
    assert p[0] == (1, 1) and p[-1] == (8, 1) and len(p) == 8


def test_astar_no_path():
    w = open_world()
    w.grid[:, 6] = 1
    assert astar(w.grid, (1, 1), (10, 10)) is None


def test_astar_avoids_obstacles():
    w = open_world()
    w.grid[1:9, 5] = 1
    p = astar(w.grid, (1, 1), (10, 1))
    assert p and all(w.grid[y, x] == 0 for x, y in p)


def test_robot_blocked_by_wall():
    w = open_world()
    r = Robot(1.5, 1.5, theta=np.pi)  # facing the left wall
    for _ in range(50):
        r.step(1.0, 0.0, 0.1, w)
    assert r.x >= 1.0


def test_lidar_measures_wall_distance():
    w = open_world()
    r = Robot(5.5, 5.5, theta=0.0)
    ranges = Lidar(n_beams=4, max_range=20).scan(r, w)
    # beam 2 of 4 points along theta=0 -> right wall at x=11, ~5.5 away
    assert abs(ranges[2] - 5.5) < 0.2


def test_qlearning_learns_path():
    w = open_world(8, 8)
    ql = QLearner(w.grid, goal=(6, 6))
    ql.train((1, 1), episodes=800)
    path = ql.greedy_path((1, 1))
    assert path is not None and path[-1] == (6, 6)


def test_navigate_reaches_goal_with_hidden_obstacles():
    w = open_world(20, 12)
    w.grid[2:9, 10] = 1  # wall the robot cannot know about upfront
    res = navigate(w, (1, 1), (18, 10))
    assert res.reached and res.replans >= 1
