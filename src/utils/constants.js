// ============================================================
// CONSTANTS & INITIAL STATE
// ============================================================
export const GRID_SIZE = 12;
export const CELL_TYPES = { EMPTY: 0, WALL: 1, FIRE: 2, COLLAPSE: 3, ROAD: 4 };

const VICTIM_TEMPLATES = [
  { id: "V1", name: "Alice", row: 2, col: 3, severity: "critical", severityScore: 3, age: 45, vitalScore: 2, timeTrapped: 8 },
  { id: "V2", name: "Bob",   row: 4, col: 9, severity: "critical", severityScore: 3, age: 62, vitalScore: 1, timeTrapped: 12 },
  { id: "V3", name: "Carol", row: 6, col: 2, severity: "moderate", severityScore: 2, age: 33, vitalScore: 3, timeTrapped: 4 },
  { id: "V4", name: "David", row: 9, col: 6, severity: "moderate", severityScore: 2, age: 28, vitalScore: 4, timeTrapped: 3 },
  { id: "V5", name: "Eve",   row: 11, col: 9, severity: "minor",    severityScore: 1, age: 19, vitalScore: 5, timeTrapped: 1 },
];

const rand = (min, max) => Math.floor(Math.random() * (max - min + 1)) + min;

const buildVictim = (base, suffix = "") => ({
  ...base,
  id: suffix ? `V${suffix}` : base.id,
  name: suffix ? `Victim ${suffix}` : base.name,
  rescued: false,
  alive: true,
  survivalProb: null,
  assignedTo: null,
});

const randomExtraVictim = (id, row, col) => {
  const severityRoll = Math.random();
  const severity = severityRoll > 0.66 ? "critical" : severityRoll > 0.33 ? "moderate" : "minor";
  const severityScore = severity === "critical" ? 3 : severity === "moderate" ? 2 : 1;
  return {
    id: `V${id}`,
    name: `Victim ${id}`,
    row,
    col,
    severity,
    severityScore,
    age: rand(18, 72),
    vitalScore: rand(1, 5),
    timeTrapped: rand(1, 12),
    rescued: false,
    alive: true,
    survivalProb: null,
    assignedTo: null,
  };
};

const pickRandomRoadCells = (grid, count, forbidden = []) => {
  const forbiddenSet = new Set(forbidden.map(({ row, col }) => `${row},${col}`));
  const candidates = [];
  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      if (grid[r][c] === CELL_TYPES.ROAD && !forbiddenSet.has(`${r},${c}`)) {
        candidates.push({ row: r, col: c });
      }
    }
  }
  const picks = [];
  while (picks.length < count && candidates.length > 0) {
    const idx = Math.floor(Math.random() * candidates.length);
    picks.push(candidates.splice(idx, 1)[0]);
  }
  return picks;
};

export const INITIAL_GRID = () => {
  const g = Array.from({ length: GRID_SIZE }, () => Array(GRID_SIZE).fill(CELL_TYPES.ROAD));
  // Walls / buildings
  [[1,1],[1,2],[2,1],[3,5],[3,6],[4,5],[5,1],[5,2],[5,3],[6,8],[6,9],[7,8],[8,3],[8,4],[9,9],[9,10],[10,1],[10,2],[11,5],[11,6]].forEach(([r,c])=>g[r][c]=CELL_TYPES.WALL);
  // Fire zones
  [[2,7],[2,8],[3,7],[3,8]].forEach(([r,c])=>g[r][c]=CELL_TYPES.FIRE);
  // Collapse zones
  [[7,1],[7,2],[8,1]].forEach(([r,c])=>g[r][c]=CELL_TYPES.COLLAPSE);
  return g;
};

export const generateVictims = (count = rand(5, 7), grid = INITIAL_GRID(), forbidden = []) => {
  const targetCount = Math.max(5, Math.min(7, count));
  const placements = pickRandomRoadCells(grid, targetCount, forbidden);
  const victims = VICTIM_TEMPLATES.slice(0, Math.min(5, targetCount)).map((v, idx) => buildVictim(v, placements[idx]?.row ?? v.row, placements[idx]?.col ?? v.col));

  while (victims.length < targetCount) {
    const pos = placements[victims.length];
    if (!pos) break;
    victims.push(randomExtraVictim(victims.length + 1, pos.row, pos.col));
  }

  return victims;
};

export const createInitialState = () => {
  const grid = INITIAL_GRID();
  const victims = generateVictims(rand(5, 7), grid);
  const resources = generateResources(grid, victims);
  return { grid, victims, resources };
};

export const generateResources = (grid = INITIAL_GRID(), victims = []) => {
  const forbidden = victims.map(v => ({ row: v.row, col: v.col }));
  const placements = pickRandomRoadCells(grid, 5, forbidden);
  const [a1, a2, rt, h1, h2] = placements;
  return {
    ambulances: [
      { id: "A1", name: "Ambulance 1", row: a1?.row ?? 0, col: a1?.col ?? 0, capacity: 2, passengers: [], busy: false, route: [], routeIndex: 0 },
      { id: "A2", name: "Ambulance 2", row: a2?.row ?? GRID_SIZE - 1, col: a2?.col ?? GRID_SIZE - 1, capacity: 2, passengers: [], busy: false, route: [], routeIndex: 0 },
    ],
    rescueTeam: { id: "RT", name: "Rescue Team", row: rt?.row ?? GRID_SIZE - 1, col: rt?.col ?? 0, busy: false, currentTarget: null, route: [], routeIndex: 0 },
    hospitals: [
      { id: "H1", name: "Hospital 1", row: h1?.row ?? 0, col: h1?.col ?? Math.floor(GRID_SIZE / 2) },
      { id: "H2", name: "Hospital 2", row: h2?.row ?? GRID_SIZE - 1, col: h2?.col ?? GRID_SIZE - 1 },
    ],
    medKits: 5,
  };
};

export const INITIAL_RESOURCES = {
  ...generateResources(INITIAL_GRID(), generateVictims(5, INITIAL_GRID())),
};