"""Fast deterministic 2D maze generator (iterative DFS + BFS longest shortest-path)."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_CARVE_DIRS = ((-2, 0), (2, 0), (0, -2), (0, 2))


def _bfs_distances(open_mask: np.ndarray, start: tuple[int, int]) -> tuple[np.ndarray, dict[tuple[int, int], tuple[int, int]]]:
    h, w = open_mask.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    q: deque[tuple[int, int]] = deque([start])
    dist[start] = 0

    while q:
        r, c = q.popleft()
        d = dist[r, c]
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and open_mask[nr, nc] and dist[nr, nc] == -1:
                dist[nr, nc] = d + 1
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))
    return dist, parent


def bfs_shortest_path(
    open_mask: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]] | None:
    """Return shortest 4-connected path from start to goal, or None if unreachable."""
    dist, parent = _bfs_distances(open_mask, start)
    if dist[goal] < 0:
        return None
    path = [goal]
    cur = goal
    while cur != start:
        cur = parent[cur]
        path.append(cur)
    path.reverse()
    return path


def generate_maze(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate a perfect 2D maze on an odd (size x size) grid.

    Returns:
      inp: float32 array (3, size, size) -> [open_mask, start_onehot, goal_onehot]
      target: int64 array (size, size) -> 1 on shortest path (incl. start & goal), 0 elsewhere
      path_len: int number of cells in shortest path
    """
    if size % 2 == 0 or size < 5:
        raise ValueError(f"Maze size must be an odd integer >= 5, got {size}.")

    open_mask = np.zeros((size, size), dtype=np.float32)
    # Start DFS at a random odd interior cell
    odd_coords = np.arange(1, size, 2)
    sr = int(rng.choice(odd_coords))
    sc = int(rng.choice(odd_coords))
    open_mask[sr, sc] = 1.0
    stack = [(sr, sc)]

    while stack:
        r, c = stack[-1]
        candidates = []
        for dr, dc in _CARVE_DIRS:
            nr, nc = r + dr, c + dc
            if 1 <= nr < size - 1 and 1 <= nc < size - 1 and open_mask[nr, nc] == 0.0:
                candidates.append((nr, nc, r + dr // 2, c + dc // 2))
        if not candidates:
            stack.pop()
            continue
        nr, nc, mr, mc = candidates[int(rng.integers(0, len(candidates)))]
        open_mask[mr, mc] = 1.0
        open_mask[nr, nc] = 1.0
        stack.append((nr, nc))

    # Pick a far pair using double-BFS (near-diameter path -> nontrivial winding solutions)
    open_bool = open_mask > 0.5
    d0, _ = _bfs_distances(open_bool, (sr, sc))
    far_idx = int(np.argmax(d0))
    start = (far_idx // size, far_idx % size)

    d1, parent = _bfs_distances(open_bool, start)
    goal_idx = int(np.argmax(d1))
    goal = (goal_idx // size, goal_idx % size)

    # Reconstruct shortest path
    target = np.zeros((size, size), dtype=np.int64)
    cur = goal
    path_len = 1
    target[cur] = 1
    while cur != start:
        cur = parent[cur]
        target[cur] = 1
        path_len += 1

    inp = np.zeros((3, size, size), dtype=np.float32)
    inp[0] = open_mask
    inp[1, start[0], start[1]] = 1.0
    inp[2, goal[0], goal[1]] = 1.0
    return inp, target, path_len


def generate_maze_split(
    size: int,
    count: int,
    seed: int = 42,
    cache_dir: str | Path | None = None,
    split_name: str = "train",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (or load cached) arrays of mazes: (inputs, targets, path_lens)."""
    cache_path: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir) / "mazes"
        cdir.mkdir(parents=True, exist_ok=True)
        cache_path = cdir / f"mazes_{split_name}_{size}x{size}_n{count}_s{seed}.npz"
        if cache_path.exists():
            data = np.load(cache_path)
            return data["inputs"], data["targets"], data["path_lens"]

    rng = np.random.default_rng(seed)
    inputs = np.zeros((count, 3, size, size), dtype=np.float32)
    targets = np.zeros((count, size, size), dtype=np.int64)
    path_lens = np.zeros((count,), dtype=np.int32)
    for i in range(count):
        inp, tgt, plen = generate_maze(size, rng)
        inputs[i] = inp
        targets[i] = tgt
        path_lens[i] = plen

    if cache_path is not None:
        np.savez_compressed(cache_path, inputs=inputs, targets=targets, path_lens=path_lens)
    return inputs, targets, path_lens


class MazeDataset(Dataset):
    """Simple tensor dataset wrapping pre-generated maze arrays."""

    def __init__(self, inputs: np.ndarray, targets: np.ndarray, path_lens: np.ndarray | None = None) -> None:
        self.inputs = torch.from_numpy(inputs).float()
        self.targets = torch.from_numpy(targets).long()
        self.path_lens = path_lens

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.targets[idx]
