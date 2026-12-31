"""Unit tests for procedural 2D maze generator and BFS shortest path validity."""

import numpy as np

from looped_vision.data.mazes import bfs_shortest_path, generate_maze, generate_maze_split


def test_generated_maze_is_solvable_and_valid():
    rng = np.random.default_rng(123)
    for size in (9, 13, 19, 25):
        inp, target, path_len = generate_maze(size, rng)
        assert inp.shape == (3, size, size)
        assert target.shape == (size, size)

        open_mask = inp[0] > 0.5
        starts = np.argwhere(inp[1] > 0.5)
        goals = np.argwhere(inp[2] > 0.5)
        assert len(starts) == 1 and len(goals) == 1
        start = tuple(int(v) for v in starts[0])
        goal = tuple(int(v) for v in goals[0])
        assert start != goal
        assert open_mask[start] and open_mask[goal]

        path = bfs_shortest_path(open_mask, start, goal)
        assert path is not None
        assert len(path) == path_len
        assert int(target.sum()) == path_len
        # Every target cell must be an open corridor cell
        assert np.all(open_mask[target == 1])


def test_generate_maze_split_caching(tmp_path):
    x1, y1, l1 = generate_maze_split(9, 10, seed=7, cache_dir=tmp_path, split_name="unit")
    x2, y2, l2 = generate_maze_split(9, 10, seed=7, cache_dir=tmp_path, split_name="unit")
    assert np.array_equal(x1, x2)
    assert np.array_equal(y1, y2)
    assert np.array_equal(l1, l2)
