// ============================================================
// CSP ALLOCATION
// ============================================================
export const cspAllocate = (victims, ambulances, rescueTeam) => {
  const alive = victims.filter(v => v.alive && !v.rescued);
  const sorted = [...alive].sort((a,b) => {
    if (b.severityScore !== a.severityScore) return b.severityScore - a.severityScore;
    return a.timeTrapped - b.timeTrapped; // MRV: most constrained first
  });
  const assignment = {};
  const ambulanceFill = { A1: 0, A2: 0 };
  let rtAssigned = false;
  for (const victim of sorted) {
    let assigned = false;
    // Try ambulances first for critical/moderate
    if (victim.severityScore >= 2) {
      for (const amb of ambulances) {
        if (ambulanceFill[amb.id] < amb.capacity) {
          assignment[victim.id] = { resource: amb.id, type: "ambulance" };
          ambulanceFill[amb.id]++;
          assigned = true;
          break;
        }
      }
    }
    // Forward checking: if ambulances full, use rescue team for moderate
    if (!assigned && !rtAssigned && victim.severityScore >= 1) {
      assignment[victim.id] = { resource: "RT", type: "rescue_team" };
      rtAssigned = true;
      assigned = true;
    }
    // Minor victims or overflow
    if (!assigned) {
      for (const amb of ambulances) {
        if (ambulanceFill[amb.id] < amb.capacity) {
          assignment[victim.id] = { resource: amb.id, type: "ambulance" };
          ambulanceFill[amb.id]++;
          assigned = true; break;
        }
      }
    }
    if (!assigned) assignment[victim.id] = { resource: "QUEUE", type: "queued" };
  }
  return assignment;
};