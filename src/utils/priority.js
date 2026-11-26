import { CELL_TYPES, GRID_SIZE } from './constants.js';
import { heuristic } from './pathfinding.js';
import { fuzzyRisk } from './fuzzy.js';
import { knnPredict, naiveBayesPredict } from './ml.js';

// ============================================================
// PRIORITY SCORING
// ============================================================
export const prioritizeVictims = (victims, grid) => {
  return victims.filter(v=>v.alive&&!v.rescued).map(v => {
    // Find nearest fire/collapse
    let minFire = 999, minCollapse = 999;
    for (let r=0;r<GRID_SIZE;r++) for (let c=0;c<GRID_SIZE;c++) {
      if (grid[r][c]===CELL_TYPES.FIRE) minFire=Math.min(minFire,heuristic(v.row,v.col,r,c));
      if (grid[r][c]===CELL_TYPES.COLLAPSE) minCollapse=Math.min(minCollapse,heuristic(v.row,v.col,r,c));
    }
    const fuzzy = fuzzyRisk(minFire, minCollapse, v.timeTrapped);
    const knn = knnPredict(v);
    const nb = naiveBayesPredict(v);
    const survivalProb = (knn.probability + nb.probability) / 2;
    const urgency = v.severityScore * 0.4 + (1-survivalProb) * 0.3 + fuzzy.riskScore * 0.2 + (v.timeTrapped/15) * 0.1;
    return { ...v, urgency: Math.round(urgency*100)/100, fuzzyRisk: fuzzy, survivalProb: Math.round(survivalProb*100)/100, knnResult: knn, nbResult: nb };
  }).sort((a,b) => b.urgency - a.urgency);
};