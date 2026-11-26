import { GRID_SIZE, CELL_TYPES } from './constants.js';

// ============================================================
// PATHFINDING ALGORITHMS
// ============================================================
export const getNeighbors = (grid, row, col, blockedCells = []) => {
  const dirs = [[0,1],[1,0],[0,-1],[-1,0]];
  return dirs
    .map(([dr,dc]) => [row+dr, col+dc])
    .filter(([r,c]) =>
      r >= 0 && r < GRID_SIZE && c >= 0 && c < GRID_SIZE &&
      grid[r][c] !== CELL_TYPES.WALL &&
      !blockedCells.some(b => b.row === r && b.col === c)
    );
};

export const heuristic = (r1, c1, r2, c2) => Math.abs(r1-r2) + Math.abs(c1-c2);

export const bfs = (grid, startR, startC, goalR, goalC, blocked=[]) => {
  const visited = Array.from({length:GRID_SIZE},()=>Array(GRID_SIZE).fill(false));
  const parent = Array.from({length:GRID_SIZE},()=>Array(GRID_SIZE).fill(null));
  const queue = [[startR, startC]];
  visited[startR][startC] = true;
  while (queue.length) {
    const [r, c] = queue.shift();
    if (r === goalR && c === goalC) {
      const path = [];
      let cur = [r, c];
      while (cur) { path.unshift(cur); cur = parent[cur[0]][cur[1]]; }
      return { path, nodesExplored: path.length, algorithm: "BFS" };
    }
    for (const [nr, nc] of getNeighbors(grid, r, c, blocked)) {
      if (!visited[nr][nc]) { visited[nr][nc] = true; parent[nr][nc] = [r,c]; queue.push([nr,nc]); }
    }
  }
  return { path: [], nodesExplored: 0, algorithm: "BFS" };
};

export const dfs = (grid, startR, startC, goalR, goalC, blocked=[]) => {
  const visited = Array.from({length:GRID_SIZE},()=>Array(GRID_SIZE).fill(false));
  const parent = Array.from({length:GRID_SIZE},()=>Array(GRID_SIZE).fill(null));
  const stack = [[startR, startC]];
  let explored = 0;
  while (stack.length) {
    const [r, c] = stack.pop();
    if (visited[r][c]) continue;
    visited[r][c] = true; explored++;
    if (r === goalR && c === goalC) {
      const path = [];
      let cur = [r, c];
      while (cur) { path.unshift(cur); cur = parent[cur[0]][cur[1]]; }
      return { path, nodesExplored: explored, algorithm: "DFS" };
    }
    for (const [nr, nc] of getNeighbors(grid, r, c, blocked)) {
      if (!visited[nr][nc]) { parent[nr][nc] = [r,c]; stack.push([nr,nc]); }
    }
  }
  return { path: [], nodesExplored: explored, algorithm: "DFS" };
};

export const greedyBFS = (grid, startR, startC, goalR, goalC, blocked=[]) => {
  const visited = Array.from({length:GRID_SIZE},()=>Array(GRID_SIZE).fill(false));
  const parent = Array.from({length:GRID_SIZE},()=>Array(GRID_SIZE).fill(null));
  const pq = [[heuristic(startR,startC,goalR,goalC), startR, startC]];
  let explored = 0;
  while (pq.length) {
    pq.sort((a,b)=>a[0]-b[0]);
    const [, r, c] = pq.shift();
    if (visited[r][c]) continue;
    visited[r][c] = true; explored++;
    if (r === goalR && c === goalC) {
      const path = [];
      let cur = [r, c];
      while (cur) { path.unshift(cur); cur = parent[cur[0]][cur[1]]; }
      return { path, nodesExplored: explored, algorithm: "Greedy" };
    }
    for (const [nr, nc] of getNeighbors(grid, r, c, blocked)) {
      if (!visited[nr][nc]) { parent[nr][nc]=[r,c]; pq.push([heuristic(nr,nc,goalR,goalC),nr,nc]); }
    }
  }
  return { path: [], nodesExplored: explored, algorithm: "Greedy" };
};

export const astar = (grid, startR, startC, goalR, goalC, blocked=[]) => {
  const g = Array.from({length:GRID_SIZE},()=>Array(GRID_SIZE).fill(Infinity));
  const parent = Array.from({length:GRID_SIZE},()=>Array(GRID_SIZE).fill(null));
  g[startR][startC] = 0;
  const pq = [[heuristic(startR,startC,goalR,goalC), startR, startC]];
  let explored = 0;
  while (pq.length) {
    pq.sort((a,b)=>a[0]-b[0]);
    const [, r, c] = pq.shift();
    explored++;
    if (r === goalR && c === goalC) {
      const path = [];
      let cur = [r, c];
      while (cur) { path.unshift(cur); cur = parent[cur[0]][cur[1]]; }
      return { path, nodesExplored: explored, algorithm: "A*", pathCost: g[r][c] };
    }
    for (const [nr, nc] of getNeighbors(grid, r, c, blocked)) {
      const cellRisk = grid[nr][nc] === CELL_TYPES.FIRE ? 5 : grid[nr][nc] === CELL_TYPES.COLLAPSE ? 3 : 1;
      const ng = g[r][c] + cellRisk;
      if (ng < g[nr][nc]) {
        g[nr][nc] = ng; parent[nr][nc] = [r,c];
        pq.push([ng + heuristic(nr,nc,goalR,goalC), nr, nc]);
      }
    }
  }
  return { path: [], nodesExplored: explored, algorithm: "A*" };
};

export const runAlgorithm = (algo, grid, sr, sc, gr, gc, blocked=[]) => {
  if (algo === "BFS") return bfs(grid, sr, sc, gr, gc, blocked);
  if (algo === "DFS") return dfs(grid, sr, sc, gr, gc, blocked);
  if (algo === "Greedy") return greedyBFS(grid, sr, sc, gr, gc, blocked);
  return astar(grid, sr, sc, gr, gc, blocked);
};