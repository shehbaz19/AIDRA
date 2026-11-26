// ============================================================
// FUZZY LOGIC
// ============================================================
export const fuzzyRisk = (fireDist, collapseDist, timeBlocked) => {
  const fireNear  = Math.max(0, 1 - fireDist/3);
  const fireMed   = fireDist <= 3 && fireDist >= 1 ? 1 - Math.abs(fireDist-2)/2 : 0;
  const fireFar   = Math.min(1, fireDist/5);
  const colNear   = Math.max(0, 1 - collapseDist/3);
  const timeHigh  = Math.min(1, timeBlocked/5);
  const HIGH   = Math.max(fireNear, colNear * 0.8);
  const MEDIUM = Math.max(fireMed, colNear * 0.4, timeHigh * 0.5);
  const LOW    = fireFar * 0.3;
  const total = HIGH * 0.9 + MEDIUM * 0.5 + LOW * 0.1;
  const normalizer = HIGH + MEDIUM + LOW + 0.001;
  const riskScore = Math.min(1, (HIGH * 0.9 + MEDIUM * 0.5 + LOW * 0.1) / normalizer * 1.5);
  const level = riskScore > 0.6 ? "HIGH" : riskScore > 0.3 ? "MEDIUM" : "LOW";
  return { riskScore: Math.round(riskScore * 100) / 100, level, HIGH: Math.round(HIGH*100)/100, MEDIUM: Math.round(MEDIUM*100)/100, LOW: Math.round(LOW*100)/100 };
};