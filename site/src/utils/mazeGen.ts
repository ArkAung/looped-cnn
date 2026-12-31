/**
 * Browser-side procedural 2D maze generator matching looped_vision/data/mazes.py
 * (iterative DFS recursive backtracker + double-BFS longest shortest path).
 */

export interface MazeState {
  size: number;
  open: Uint8Array; // size * size: 1 = open corridor, 0 = wall
  start: [number, number];
  goal: [number, number];
  solution: Uint8Array; // size * size: 1 = shortest path
  pathLen: number;
}

const DIRS: [number, number][] = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
];

const CARVE_DIRS: [number, number][] = [
  [-2, 0],
  [2, 0],
  [0, -2],
  [0, 2],
];

export function bfsShortestPath(
  size: number,
  open: Uint8Array,
  start: [number, number],
  goal: [number, number]
): { dist: Int32Array; parent: Int32Array; pathMask: Uint8Array; pathLen: number } {
  const n = size * size;
  const dist = new Int32Array(n).fill(-1);
  const parent = new Int32Array(n).fill(-1);
  const queue = new Int32Array(n);
  let head = 0;
  let tail = 0;

  const sIdx = start[0] * size + start[1];
  const gIdx = goal[0] * size + goal[1];
  dist[sIdx] = 0;
  queue[tail++] = sIdx;

  while (head < tail) {
    const cur = queue[head++];
    const r = Math.floor(cur / size);
    const c = cur % size;
    const d = dist[cur];
    for (const [dr, dc] of DIRS) {
      const nr = r + dr;
      const nc = c + dc;
      if (nr >= 0 && nr < size && nc >= 0 && nc < size) {
        const ni = nr * size + nc;
        if (open[ni] === 1 && dist[ni] === -1) {
          dist[ni] = d + 1;
          parent[ni] = cur;
          queue[tail++] = ni;
        }
      }
    }
  }

  const pathMask = new Uint8Array(n);
  let pathLen = 0;
  if (dist[gIdx] >= 0) {
    let cur = gIdx;
    while (cur !== -1) {
      pathMask[cur] = 1;
      pathLen++;
      if (cur === sIdx) break;
      cur = parent[cur];
    }
  }
  return { dist, parent, pathMask, pathLen };
}

export function generateMazeJS(size: number): MazeState {
  const open = new Uint8Array(size * size);
  const oddCount = Math.floor((size - 1) / 2);
  const sr = 1 + 2 * Math.floor(Math.random() * oddCount);
  const sc = 1 + 2 * Math.floor(Math.random() * oddCount);
  open[sr * size + sc] = 1;
  const stack: [number, number][] = [[sr, sc]];

  while (stack.length > 0) {
    const [r, c] = stack[stack.length - 1];
    const cands: [number, number, number, number][] = [];
    for (const [dr, dc] of CARVE_DIRS) {
      const nr = r + dr;
      const nc = c + dc;
      if (nr >= 1 && nr < size - 1 && nc >= 1 && nc < size - 1 && open[nr * size + nc] === 0) {
        cands.push([nr, nc, r + dr / 2, c + dc / 2]);
      }
    }
    if (cands.length === 0) {
      stack.pop();
      continue;
    }
    const [nr, nc, mr, mc] = cands[Math.floor(Math.random() * cands.length)];
    open[mr * size + mc] = 1;
    open[nr * size + nc] = 1;
    stack.push([nr, nc]);
  }

  // Double-BFS to pick a long nontrivial shortest path
  const d0 = bfsShortestPath(size, open, [sr, sc], [sr, sc]).dist;
  let farIdx = sr * size + sc;
  for (let i = 0; i < d0.length; i++) {
    if (d0[i] > d0[farIdx]) farIdx = i;
  }
  const start: [number, number] = [Math.floor(farIdx / size), farIdx % size];

  const d1 = bfsShortestPath(size, open, start, start).dist;
  let goalIdx = farIdx;
  for (let i = 0; i < d1.length; i++) {
    if (d1[i] > d1[goalIdx]) goalIdx = i;
  }
  const goal: [number, number] = [Math.floor(goalIdx / size), goalIdx % size];

  const res = bfsShortestPath(size, open, start, goal);
  return {
    size,
    open,
    start,
    goal,
    solution: res.pathMask,
    pathLen: res.pathLen,
  };
}

export function mazeToTensor(maze: MazeState): Float32Array {
  const { size, open, start, goal } = maze;
  const hw = size * size;
  const out = new Float32Array(3 * hw);
  for (let i = 0; i < hw; i++) {
    out[i] = open[i];
  }
  out[hw + start[0] * size + start[1]] = 1.0;
  out[2 * hw + goal[0] * size + goal[1]] = 1.0;
  return out;
}
