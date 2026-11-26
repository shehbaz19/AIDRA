import { useState, useEffect, useRef, useCallback } from "react";
import { GRID_SIZE, CELL_TYPES, createInitialState } from "./utils/constants.js";
import { runAlgorithm } from "./utils/pathfinding.js";
import { knnPredict, mlEvaluate, naiveBayesPredict } from "./utils/ml.js";
import { fuzzyRisk } from "./utils/fuzzy.js";
import { prioritizeVictims } from "./utils/priority.js";
import { cspAllocate } from "./utils/csp.js";



// ============================================================
// MAIN COMPONENT
// ============================================================
export default function AIDRA() {
  const initialStateRef = useRef(null);
  if (!initialStateRef.current) {
    initialStateRef.current = createInitialState();
  }
  const [grid, setGrid] = useState(() => initialStateRef.current.grid);
  const [victims, setVictims] = useState(() => initialStateRef.current.victims);
  const [resources, setResources] = useState(() => initialStateRef.current.resources);
  const [algorithm, setAlgorithm] = useState("A*");
  const [simRunning, setSimRunning] = useState(false);
  const [simStep, setSimStep] = useState(0);
  const [logs, setLogs] = useState([]);
  const [metrics, setMetrics] = useState({ saved: 0, avgTime: 0, riskExposure: 0, utilization: 0, steps: 0 });
  const [priority, setPriority] = useState([]);
  const [allocation, setAllocation] = useState({});
  const [mlMetrics, setMlMetrics] = useState(null);
  const [apiStatus, setApiStatus] = useState("connecting");
  const [apiVictimPredictions, setApiVictimPredictions] = useState([]);
  const [algComparison, setAlgComparison] = useState([]);
  const [activeTab, setActiveTab] = useState("simulation");
  const [hoveredCell, setHoveredCell] = useState(null);
  const [highlightedPath, setHighlightedPath] = useState([]);
  const [blockedCells, setBlockedCells] = useState([]);
  const [simDone, setSimDone] = useState(false);
  const simRef = useRef(null);
  const stepRef = useRef(0);
  const stateRef = useRef({ victims: initialStateRef.current.victims, resources: initialStateRef.current.resources, grid: initialStateRef.current.grid, blockedCells: [], step: 0 });

  const addLog = useCallback((msg, type="info") => {
    setLogs(prev => [{id: Date.now()+Math.random(), time: stateRef.current.step, msg, type}, ...prev].slice(0,100));
  }, []);

  useEffect(() => {
    let alive = true;
    const loadBackendSummary = async () => {
      try {
        const res = await fetch("http://127.0.0.1:5000/api/summary");
        if (!res.ok) throw new Error(`summary request failed: ${res.status}`);
        const data = await res.json();
        if (!alive) return;
        setApiStatus("online");
        setMlMetrics({
          knn: {
            accuracy: data.models?.KNN?.accuracy ?? 0,
            precision: data.models?.KNN?.precision ?? 0,
            recall: data.models?.KNN?.recall ?? 0,
            f1: data.models?.KNN?.f1 ?? 0,
          },
          nb: {
            accuracy: data.models?.["Naive Bayes"]?.accuracy ?? 0,
            precision: data.models?.["Naive Bayes"]?.precision ?? 0,
            recall: data.models?.["Naive Bayes"]?.recall ?? 0,
            f1: data.models?.["Naive Bayes"]?.f1 ?? 0,
          },
        });
      } catch (error) {
        if (!alive) return;
        setApiStatus("offline");
        setMlMetrics(mlEvaluate());
        console.warn("Backend ML summary unavailable:", error);
      }
    };

    loadBackendSummary();
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    let alive = true;
    const controller = new AbortController();

    const loadVictimPredictions = async () => {
      if (activeTab !== "ml" || !victims.length) return;
      try {
        const res = await fetch("http://127.0.0.1:5000/api/predict-batch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ victims }),
          signal: controller.signal,
        });
        if (!res.ok) throw new Error(`batch prediction failed: ${res.status}`);
        const data = await res.json();
        if (!alive) return;
        setApiVictimPredictions(Array.isArray(data.victims) ? data.victims : []);
      } catch (error) {
        if (!alive || controller.signal.aborted) return;
        setApiVictimPredictions([]);
        console.warn("Backend batch predictions unavailable:", error);
      }
    };

    const timer = setTimeout(loadVictimPredictions, 150);
    return () => {
      alive = false;
      controller.abort();
      clearTimeout(timer);
    };
  }, [victims, activeTab]);

  const resetSim = () => {
    clearInterval(simRef.current);
    setSimRunning(false);
    const fresh = createInitialState();
    initialStateRef.current = fresh;
    const newGrid = fresh.grid;
    const newVictims = fresh.victims.map(v => ({ ...v, rescued: false, alive: true, survivalProb: null, assignedTo: null }));
    const newResources = fresh.resources;
    setGrid(newGrid);
    setVictims(newVictims);
    setResources(newResources);
    setLogs([]);
    setSimStep(0);
    setBlockedCells([]);
    setHighlightedPath([]);
    setMetrics({ saved:0, avgTime:0, riskExposure:0, utilization:0, steps:0 });
    setPriority([]);
    setAllocation({});
    setSimDone(false);
    stepRef.current = 0;
    stateRef.current = { victims: newVictims, resources: newResources, grid: newGrid, blockedCells: [], step: 0 };
  };

  const computeAlgComparison = useCallback((grid, sr, sc, gr, gc) => {
    return ["BFS","DFS","Greedy","A*"].map(a => {
      const t0 = performance.now();
      const res = runAlgorithm(a, grid, sr, sc, gr, gc);
      const t1 = performance.now();
      return { algo: a, pathLen: res.path.length, nodesExplored: res.nodesExplored, timeMs: Math.round((t1-t0)*100)/100 };
    });
  }, []);

  const runStep = useCallback(() => {
    const s = stateRef.current;
    s.step++;
    stepRef.current = s.step;
    setSimStep(s.step);

    // DYNAMIC: randomly block a road every 15 steps
    if (s.step % 15 === 0 && s.step > 0) {
      let tries = 0;
      while (tries < 50) {
        const r = Math.floor(Math.random()*GRID_SIZE), c = Math.floor(Math.random()*GRID_SIZE);
        if (s.grid[r][c] === CELL_TYPES.ROAD &&
            !s.resources.hospitals.some(h=>h.row===r&&h.col===c) &&
            !s.victims.some(v=>v.row===r&&v.col===c&&v.alive&&!v.rescued) &&
            !s.resources.ambulances.some(a=>a.row===r&&a.col===c)) {
          const newBlock = { row: r, col: c };
          s.blockedCells = [...s.blockedCells, newBlock];
          setBlockedCells([...s.blockedCells]);
          addLog(`⚠️ Road BLOCKED at [${r},${c}] — replanning routes`, "warning");
          // Force replanning
          s.resources.ambulances.forEach(a => { if (a.route.length > 0) { a.route = []; a.routeIndex = 0; a.busy = false; } });
          s.resources.rescueTeam.route = [];
          s.resources.rescueTeam.routeIndex = 0;
          break;
        }
        tries++;
      }
    }

    // PRIORITIZE
    const prioritized = prioritizeVictims(s.victims, s.grid);
    setPriority([...prioritized]);

    // CSP ALLOCATION
    const alloc = cspAllocate(s.victims, s.resources.ambulances, s.resources.rescueTeam);
    setAllocation({...alloc});

    // MOVE RESOURCES
    let riskThisStep = 0;
    let saved = 0;

    // Process ambulances
    s.resources.ambulances.forEach(amb => {
      if (amb.route.length > 0 && amb.routeIndex < amb.route.length - 1) {
        // Move along route
        amb.routeIndex++;
        const [nr, nc] = amb.route[amb.routeIndex];
        amb.row = nr; amb.col = nc;
        if (s.grid[nr][nc] === CELL_TYPES.FIRE) riskThisStep += 0.3;
        if (s.grid[nr][nc] === CELL_TYPES.COLLAPSE) riskThisStep += 0.15;

        // Check if arrived at victim
        const targetVictim = s.victims.find(v => !v.rescued && v.alive && alloc[v.id]?.resource === amb.id && v.row === nr && v.col === nc);
        if (targetVictim) {
          targetVictim.rescued = true;
          amb.passengers = [...amb.passengers, targetVictim.id];
          addLog(`🚑 ${amb.name} picked up ${targetVictim.name} (${targetVictim.severity})`, "success");
          amb.route = [];
          amb.routeIndex = 0;

          const remainingAssignedTargets = s.victims.some(
            v => !v.rescued && v.alive && alloc[v.id]?.resource === amb.id
          );
          if (amb.passengers.length > 0 && !remainingAssignedTargets) {
            let best = null, bestLen = Infinity;
            s.resources.hospitals.forEach(h => {
              const r = runAlgorithm(algorithm, s.grid, amb.row, amb.col, h.row, h.col, s.blockedCells);
              if (r.path.length > 0 && r.path.length < bestLen) {
                best = r;
                bestLen = r.path.length;
              }
            });
            if (best) {
              amb.route = best.path;
              amb.routeIndex = 0;
              amb.busy = true;
            }
          }
        }
        // Check if arrived at hospital
        const atHospital = s.resources.hospitals.find(h => h.row === nr && h.col === nc);
        if (atHospital && amb.passengers.length > 0) {
          addLog(`🏥 ${amb.name} delivered ${amb.passengers.join(",")} to ${atHospital.name}`, "success");
          amb.passengers = [];
          amb.busy = false;
          amb.route = [];
          amb.routeIndex = 0;
        }
      } else {
        // Plan new route
        const unrescued = prioritized.filter(v => !v.rescued && v.alive && alloc[v.id]?.resource === amb.id);
        if (unrescued.length > 0 && amb.passengers.length < amb.capacity) {
          const target = unrescued[0];
          const res = runAlgorithm(algorithm, s.grid, amb.row, amb.col, target.row, target.col, s.blockedCells);
          if (res.path.length > 0) {
            amb.route = res.path;
            amb.routeIndex = 0;
            amb.busy = true;
            if (s.step <= 3 || s.step % 10 === 0) {
              addLog(`🗺️ ${amb.name} → ${target.name} via ${algorithm} (${res.path.length} steps)`, "info");
              const comp = computeAlgComparison(s.grid, amb.row, amb.col, target.row, target.col);
              setAlgComparison(comp);
              setHighlightedPath(res.path.map(([r,c])=>({row:r,col:c})));
            }
          }
        } else if (amb.passengers.length > 0) {
          // Head to nearest hospital
          let best = null, bestLen = Infinity;
          s.resources.hospitals.forEach(h => {
            const r = runAlgorithm(algorithm, s.grid, amb.row, amb.col, h.row, h.col, s.blockedCells);
            if (r.path.length > 0 && r.path.length < bestLen) { best = r; bestLen = r.path.length; }
          });
          if (best) { amb.route = best.path; amb.routeIndex = 0; amb.busy = true; }
        }
      }
    });

    // Rescue team
    const rt = s.resources.rescueTeam;
    if (rt.route.length > 0 && rt.routeIndex < rt.route.length - 1) {
      rt.routeIndex++;
      const [nr, nc] = rt.route[rt.routeIndex];
      rt.row = nr; rt.col = nc;
      const tv = s.victims.find(v => !v.rescued && v.alive && alloc[v.id]?.resource === "RT" && v.row === nr && v.col === nc);
      if (tv) {
        tv.rescued = true;
        addLog(`👥 Rescue Team secured ${tv.name} at [${nr},${nc}]`, "success");
        rt.busy = false; rt.route = [];
      }
    } else {
      const rtTarget = prioritized.find(v => !v.rescued && v.alive && alloc[v.id]?.resource === "RT");
      if (rtTarget) {
        const res = runAlgorithm(algorithm, s.grid, rt.row, rt.col, rtTarget.row, rtTarget.col, s.blockedCells);
        if (res.path.length > 0) { rt.route = res.path; rt.routeIndex = 0; rt.busy = true; }
      }
    }

    // Count rescued
    saved = s.victims.filter(v=>v.rescued).length;
    const allDone = s.victims.every(v=>v.rescued||!v.alive);
    const anyAmbulanceStillCarrying = s.resources.ambulances.some(a => a.passengers.length > 0);
    if ((allDone && !anyAmbulanceStillCarrying) || s.step > 200) {
      clearInterval(simRef.current);
      setSimRunning(false);
      setSimDone(true);
      addLog(`✅ Simulation complete — ${saved}/5 victims rescued`, "success");
    }

    setVictims([...s.victims]);
    setResources({...s.resources});
    setMetrics(prev => ({
      saved, steps: s.step,
      avgTime: s.step > 0 ? Math.round(s.step * 0.5) : 0,
      riskExposure: Math.round((prev.riskExposure + riskThisStep) * 100) / 100,
      utilization: Math.round(s.resources.ambulances.filter(a=>a.busy).length / s.resources.ambulances.length * 100)
    }));
  }, [algorithm, addLog, computeAlgComparison]);

  const startSim = () => {
    if (simDone) resetSim();
    setActiveTab("simulation");
    if (!mlMetrics) {
      try {
        setMlMetrics(mlEvaluate());
      } catch (error) {
        console.error("ML evaluation failed:", error);
        setMlMetrics({
          knn: { accuracy: 0, precision: 0, recall: 0, f1: 0 },
          nb: { accuracy: 0, precision: 0, recall: 0, f1: 0 },
        });
      }
    }
    const p = prioritizeVictims(stateRef.current.victims, stateRef.current.grid);
    setPriority(p);
    addLog("🚀 Simulation started — analyzing victims...", "info");
    p.forEach((v,i) => addLog(`#${i+1} Priority: ${v.name} — urgency ${v.urgency} (${v.severity}, survival ${Math.round(v.survivalProb*100)}%)`, "info"));
    setSimRunning(true);
  };

  useEffect(() => {
    if (simRunning) {
      simRef.current = setInterval(runStep, 600);
    } else {
      clearInterval(simRef.current);
    }
    return () => clearInterval(simRef.current);
  }, [simRunning, runStep]);

  // Pause/resume
  const toggleSim = () => {
    if (simDone) { resetSim(); return; }
    if (simRunning) { setSimRunning(false); } else { startSim(); }
  };

  // CELL COLORS
  const getCellStyle = (r, c) => {
    const type = grid[r][c];
    const isBlocked = blockedCells.some(b=>b.row===r&&b.col===c);
    const isPath = highlightedPath.some(p=>p.row===r&&p.col===c);
    const victim = victims.find(v=>v.row===r&&v.col===c&&v.alive&&!v.rescued);
    const rescuedHere = victims.find(v=>v.row===r&&v.col===c&&v.rescued);
    const amb = resources.ambulances.find(a=>a.row===r&&a.col===c);
    const rt = resources.rescueTeam.row===r&&resources.rescueTeam.col===c;
    const hosp = resources.hospitals.find(h=>h.row===r&&h.col===c);
    if (hosp) return { bg: "#0f6e56", border: "#1D9E75", label: "H", labelColor: "#9FE1CB" };
    if (amb) return { bg: "#185FA5", border: "#378ADD", label: amb.id, labelColor: "#B5D4F4" };
    if (rt) return { bg: "#853b1f", border: "#c85a2a", label: "RT", labelColor: "#F5C4B3" };
    if (victim) {
      const colors = { critical: { bg:"#791F1F", border:"#E24B4A", label:"!", lc:"#F7C1C1" }, moderate: { bg:"#633806", border:"#BA7517", label:"!", lc:"#FAC775" }, minor: { bg:"#3B6D11", border:"#639922", label:"!", lc:"#C0DD97" } };
      const col = colors[victim.severity];
      return { bg: col.bg, border: col.border, label: victim.id, labelColor: col.lc };
    }
    if (rescuedHere) return { bg:"#1a2a1a", border:"#3B6D11", label:"✓", labelColor:"#C0DD97" };
    if (isBlocked) return { bg:"#2C2C2A", border:"#888780", label:"✗", labelColor:"#B4B2A9" };
    if (isPath) return { bg:"#26215C", border:"#7F77DD", label:"", labelColor:"" };
    if (type===CELL_TYPES.WALL) return { bg:"#1a1a18", border:"#444441", label:"", labelColor:"" };
    if (type===CELL_TYPES.FIRE) return { bg:"#4A1B0C", border:"#D85A30", label:"🔥", labelColor:"" };
    if (type===CELL_TYPES.COLLAPSE) return { bg:"#2C2C2A", border:"#888780", label:"⚠", labelColor:"#B4B2A9" };
    return { bg:"#0e1117", border:"#1a1f2b", label:"", labelColor:"" };
  };

  const severityColor = s => s==="critical"?"#E24B4A":s==="moderate"?"#EF9F27":"#639922";
  const pct = n => `${Math.round((Number.isFinite(n) ? n : 0)*100)}%`;
  const mlVictimPredictions = (() => {
    try {
      if (apiVictimPredictions.length > 0) {
        return apiVictimPredictions.map(v => {
          const local = victims.find(x => x.id === v.id);
          return {
            id: v.id,
            name: v.name,
            severity: local?.severity ?? "moderate",
            knn: v.predictions?.KNN ?? knnPredict(local),
            nb: v.predictions?.["Naive Bayes"] ?? naiveBayesPredict(local),
          };
        });
      }
      return Array.isArray(victims)
        ? victims.map(v => ({
            id: v.id,
            name: v.name,
            severity: v.severity,
            knn: knnPredict(v),
            nb: naiveBayesPredict(v),
          }))
        : [];
    } catch (error) {
      console.error("ML preview failed:", error);
      return [];
    }
  })();

  const liveFuzzyTests = (() => {
    const activeVictims = victims.filter(v => v.alive && !v.rescued);
    const manhattan = (aRow, aCol, bRow, bCol) => Math.abs(aRow - bRow) + Math.abs(aCol - bCol);
    const nearestDist = (row, col, cellType) => {
      const points = [];
      for (let r = 0; r < GRID_SIZE; r++) {
        for (let c = 0; c < GRID_SIZE; c++) {
          if (grid[r][c] === cellType) points.push({ row: r, col: c });
        }
      }
      if (points.length === 0) return Math.max(GRID_SIZE, GRID_SIZE);
      return points.reduce((best, p) => Math.min(best, manhattan(row, col, p.row, p.col)), Infinity);
    };

    const samples = activeVictims.slice(0, 3).map((v, idx) => {
      const fireDist = nearestDist(v.row, v.col, CELL_TYPES.FIRE);
      const collapseDist = nearestDist(v.row, v.col, CELL_TYPES.COLLAPSE);
      const timeBlocked = Math.max(1, simStep + idx + 1);
      return {
        id: v.id,
        name: v.name,
        fireDist,
        collapseDist,
        timeBlocked,
        fuzzy: fuzzyRisk(fireDist, collapseDist, timeBlocked),
      };
    });

    if (samples.length > 0) return samples;

    return [
      { id: "N1", name: "No active victims", fireDist: 0, collapseDist: 0, timeBlocked: Math.max(1, simStep || 1), fuzzy: fuzzyRisk(0, 0, Math.max(1, simStep || 1)) },
    ];
  })();

  return (
    <div style={{ background:"#080c14", minHeight:"100vh", fontFamily:"'DM Mono', 'Courier New', monospace", color:"#c2d4f0", padding:"0" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Space+Grotesk:wght@400;500;600;700&display=swap');
        * { box-sizing: border-box; }
        ::-webkit-scrollbar { width: 4px; } ::-webkit-scrollbar-track { background: #0e1117; } ::-webkit-scrollbar-thumb { background: #2a3548; border-radius: 2px; }
        .cell { transition: all 0.15s ease; cursor: default; }
        .cell:hover { filter: brightness(1.4); }
        .pulse { animation: pulse 1.5s ease-in-out infinite; }
        @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.6} }
        .tab { cursor:pointer; padding:6px 14px; border-radius:4px; font-size:11px; letter-spacing:0.08em; font-family:'DM Mono',monospace; transition:all 0.15s; border:1px solid transparent; }
        .tab.active { background:#1a2a4a; border-color:#378ADD; color:#85B7EB; }
        .tab:not(.active) { color:#5a7090; } .tab:not(.active):hover { color:#85B7EB; background:#111820; }
        .algo-btn { cursor:pointer; padding:5px 12px; border-radius:4px; font-size:11px; font-family:'DM Mono',monospace; transition:all 0.15s; border:1px solid #1a2a3a; background:#0e1a26; color:#4a7aaa; }
        .algo-btn.active { background:#1a3050; border-color:#378ADD; color:#85B7EB; }
        .algo-btn:hover { border-color:#378ADD; color:#85B7EB; }
        .run-btn { cursor:pointer; padding:10px 28px; border-radius:6px; font-family:'DM Mono',monospace; font-size:12px; letter-spacing:0.1em; transition:all 0.2s; border:1px solid; }
        .run-btn:hover { filter:brightness(1.2); transform:translateY(-1px); }
        .log-item { font-size:11px; padding:4px 8px; border-left:2px solid; margin-bottom:2px; border-radius:0 3px 3px 0; }
        .metric-card { background:#0e1a26; border:1px solid #1a2a3a; border-radius:6px; padding:12px; }
        .section-label { font-size:10px; letter-spacing:0.15em; color:#3a5070; text-transform:uppercase; margin-bottom:8px; }
        .victim-row { background:#0a1218; border:1px solid #141e28; border-radius:4px; padding:8px 10px; margin-bottom:4px; font-size:11px; }
        .bar { height:4px; border-radius:2px; background:#1a2a3a; overflow:hidden; }
        .bar-fill { height:100%; border-radius:2px; transition:width 0.5s; }
        .scrollable { overflow-y:auto; scrollbar-width:thin; }
        .glow-red { box-shadow: 0 0 8px #E24B4A44; }
        .glow-amber { box-shadow: 0 0 8px #EF9F2744; }
        .stat-num { font-family:'Space Grotesk',sans-serif; font-size:22px; font-weight:700; }
      `}</style>

      {/* HEADER */}
      <div style={{ background:"#080c14", borderBottom:"1px solid #141e28", padding:"12px 20px", display:"flex", alignItems:"center", justifyContent:"space-between" }}>
        <div style={{ display:"flex", alignItems:"center", gap:"12px" }}>
          <div style={{ width:32, height:32, background:"linear-gradient(135deg,#E24B4A,#185FA5)", borderRadius:6, display:"flex", alignItems:"center", justifyContent:"center", fontSize:14 }}>⚡</div>
          <div>
            <div style={{ fontFamily:"'Space Grotesk',sans-serif", fontWeight:700, fontSize:15, color:"#e0ecff", letterSpacing:"0.05em" }}>AIDRA</div>
            <div style={{ fontSize:10, color:"#3a5070", letterSpacing:"0.12em" }}>ADAPTIVE INTELLIGENT DISASTER RESPONSE AGENT</div>
          </div>
        </div>
        <div style={{ display:"flex", gap:"8px", alignItems:"center" }}>
          <div style={{ fontSize:10, color:"#3a5070", marginRight:4 }}>STEP</div>
          <div style={{ fontFamily:"'Space Grotesk',sans-serif", fontSize:18, fontWeight:700, color:"#85B7EB", minWidth:40 }}>{simStep}</div>
          <div style={{ width:1, height:24, background:"#141e28" }}/>
          <button className={`run-btn ${simRunning?"pulse":""}`}
            style={{ background: simRunning?"#1a1220":"#0a1c30", borderColor: simRunning?"#E24B4A":"#378ADD", color: simRunning?"#E24B4A":"#85B7EB" }}
            onClick={toggleSim}>
            {simDone?"↺ RESET":simRunning?"⏸ PAUSE":"▶ RUN SIM"}
          </button>
          <button className="run-btn" style={{ background:"#0e1117", borderColor:"#1a2a3a", color:"#4a7aaa" }} onClick={resetSim}>↺ RESET</button>
        </div>
      </div>

      <div style={{ display:"flex", height:"calc(100vh - 57px)" }}>
        {/* LEFT PANEL */}
        <div style={{ width:280, borderRight:"1px solid #141e28", display:"flex", flexDirection:"column", overflow:"hidden" }}>
          {/* Algorithm selector */}
          <div style={{ padding:"12px", borderBottom:"1px solid #141e28" }}>
            <div className="section-label">PATHFINDING ALGORITHM</div>
            <div style={{ display:"flex", flexWrap:"wrap", gap:4 }}>
              {["BFS","DFS","Greedy","A*"].map(a=>(
                <button key={a} className={`algo-btn ${algorithm===a?"active":""}`} onClick={()=>setAlgorithm(a)}>{a}</button>
              ))}
            </div>
          </div>

          {/* Tabs */}
          <div style={{ padding:"8px 12px", borderBottom:"1px solid #141e28", display:"flex", gap:4, flexWrap:"wrap" }}>
            {["simulation","victims","resources","ml"].map(t=>(
              <div key={t} className={`tab ${activeTab===t?"active":""}`} onClick={()=>setActiveTab(t)}>{t.toUpperCase()}</div>
            ))}
          </div>

          <div className="scrollable" style={{ flex:1, padding:"12px" }}>
            {activeTab==="simulation" && (
              <div>
                {/* METRICS */}
                <div className="section-label">PERFORMANCE METRICS</div>
                <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:6, marginBottom:12 }}>
                  {[
                    { label:"SAVED", val: metrics.saved, suffix:"/5", color:"#1D9E75" },
                    { label:"STEPS", val: metrics.steps, suffix:"", color:"#378ADD" },
                    { label:"RISK EXP.", val: metrics.riskExposure, suffix:"", color:"#E24B4A" },
                    { label:"UTIL %", val: metrics.utilization, suffix:"%", color:"#EF9F27" },
                  ].map(m=>(
                    <div key={m.label} className="metric-card">
                      <div className="section-label" style={{ marginBottom:4 }}>{m.label}</div>
                      <div className="stat-num" style={{ color: m.color, fontSize:18 }}>{m.val}{m.suffix}</div>
                    </div>
                  ))}
                </div>

                {/* Algorithm comparison */}
                {algComparison.length > 0 && (
                  <div style={{ marginBottom:12 }}>
                    <div className="section-label">ALGORITHM COMPARISON</div>
                    <table style={{ width:"100%", fontSize:10, borderCollapse:"collapse" }}>
                      <thead><tr style={{ color:"#3a5070" }}>
                        <td style={{ padding:"3px 4px" }}>ALGO</td>
                        <td style={{ padding:"3px 4px" }}>LEN</td>
                        <td style={{ padding:"3px 4px" }}>NODES</td>
                        <td style={{ padding:"3px 4px" }}>MS</td>
                      </tr></thead>
                      <tbody>{algComparison.map(a=>(
                        <tr key={a.algo} style={{ color: a.algo===algorithm?"#85B7EB":"#5a7090", background: a.algo===algorithm?"#0e1a26":"transparent" }}>
                          <td style={{ padding:"3px 4px", fontWeight: a.algo===algorithm?"500":"400" }}>{a.algo}</td>
                          <td style={{ padding:"3px 4px" }}>{a.pathLen}</td>
                          <td style={{ padding:"3px 4px" }}>{a.nodesExplored}</td>
                          <td style={{ padding:"3px 4px" }}>{a.timeMs}</td>
                        </tr>
                      ))}</tbody>
                    </table>
                  </div>
                )}

                {/* CSP Allocation */}
                {Object.keys(allocation).length > 0 && (
                  <div>
                    <div className="section-label">CSP RESOURCE ALLOCATION</div>
                    {Object.entries(allocation).map(([vid, asgn]) => {
                      const v = victims.find(x=>x.id===vid);
                      if (!v) return null;
                      return (
                        <div key={vid} style={{ display:"flex", justifyContent:"space-between", fontSize:10, padding:"3px 0", borderBottom:"1px solid #0e1520", color:"#5a7090" }}>
                          <span style={{ color: severityColor(v.severity) }}>{vid}</span>
                          <span>{asgn.resource}</span>
                          <span style={{ color:"#3a5070" }}>{asgn.type.toUpperCase()}</span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {activeTab==="victims" && (
              <div>
                <div className="section-label">VICTIM PRIORITY QUEUE</div>
                {(priority.length > 0 ? priority : victims.filter(v=>v.alive&&!v.rescued)).map((v,i) => (
                  <div key={v.id} className="victim-row">
                    <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:6 }}>
                      <div style={{ display:"flex", gap:6, alignItems:"center" }}>
                        <span style={{ color:"#3a5070", fontSize:10 }}>#{i+1}</span>
                        <span style={{ fontFamily:"'Space Grotesk',sans-serif", fontWeight:600, fontSize:12, color:"#c2d4f0" }}>{v.name}</span>
                        <span style={{ fontSize:9, padding:"1px 5px", borderRadius:2, background: v.severity==="critical"?"#2a0a0a":v.severity==="moderate"?"#2a1a04":"#0a1a0a", color: severityColor(v.severity), border:`1px solid ${severityColor(v.severity)}44` }}>{v.severity.toUpperCase()}</span>
                      </div>
                      <span style={{ color:"#3a5070", fontSize:9 }}>[{v.row},{v.col}]</span>
                    </div>
                    {v.urgency !== undefined && (
                      <>
                        <div style={{ display:"flex", justifyContent:"space-between", fontSize:10, marginBottom:3 }}>
                          <span style={{ color:"#3a5070" }}>Urgency</span>
                          <span style={{ color:"#EF9F27" }}>{v.urgency}</span>
                        </div>
                        <div className="bar" style={{ marginBottom:4 }}>
                          <div className="bar-fill" style={{ width:`${v.urgency*100}%`, background:"#EF9F27" }}/>
                        </div>
                        <div style={{ display:"flex", justifyContent:"space-between", fontSize:10, marginBottom:3 }}>
                          <span style={{ color:"#3a5070" }}>Survival Prob</span>
                          <span style={{ color: v.survivalProb>0.6?"#1D9E75":v.survivalProb>0.4?"#EF9F27":"#E24B4A" }}>{pct(v.survivalProb)}</span>
                        </div>
                        <div className="bar" style={{ marginBottom:4 }}>
                          <div className="bar-fill" style={{ width:`${v.survivalProb*100}%`, background: v.survivalProb>0.6?"#1D9E75":v.survivalProb>0.4?"#EF9F27":"#E24B4A" }}/>
                        </div>
                        {v.fuzzyRisk && (
                          <div style={{ fontSize:9, color:"#3a5070" }}>
                            Fuzzy Risk: <span style={{ color: v.fuzzyRisk.level==="HIGH"?"#E24B4A":v.fuzzyRisk.level==="MEDIUM"?"#EF9F27":"#1D9E75" }}>{v.fuzzyRisk.level}</span> ({v.fuzzyRisk.riskScore})
                          </div>
                        )}
                      </>
                    )}
                    {v.rescued && <div style={{ fontSize:9, color:"#1D9E75", marginTop:3 }}>✓ RESCUED</div>}
                    {!v.alive && <div style={{ fontSize:9, color:"#E24B4A", marginTop:3 }}>✗ DECEASED</div>}
                  </div>
                ))}
              </div>
            )}

            {activeTab==="resources" && (
              <div>
                <div className="section-label">AMBULANCES</div>
                {resources.ambulances.map(amb => (
                  <div key={amb.id} className="victim-row" style={{ marginBottom:8 }}>
                    <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center" }}>
                      <span style={{ fontFamily:"'Space Grotesk',sans-serif", color:"#85B7EB", fontWeight:600, fontSize:12 }}>{amb.id}</span>
                      <span style={{ fontSize:9, color: amb.busy?"#EF9F27":"#3a5070", background: amb.busy?"#2a1a04":"transparent", padding:"1px 4px", borderRadius:2, border:`1px solid ${amb.busy?"#EF9F2744":"transparent"}` }}>{amb.busy?"EN ROUTE":"STANDBY"}</span>
                    </div>
                    <div style={{ fontSize:10, color:"#3a5070", marginTop:4 }}>Pos: [{amb.row},{amb.col}] | Cap: {amb.passengers.length}/{amb.capacity}</div>
                    {amb.passengers.length > 0 && <div style={{ fontSize:10, color:"#1D9E75" }}>Carrying: {amb.passengers.join(", ")}</div>}
                    {amb.route.length > 0 && <div style={{ fontSize:9, color:"#3a5070" }}>Route: {amb.route.length - amb.routeIndex} steps remaining</div>}
                  </div>
                ))}
                <div className="section-label" style={{ marginTop:8 }}>RESCUE TEAM</div>
                <div className="victim-row">
                  <div style={{ display:"flex", justifyContent:"space-between" }}>
                    <span style={{ fontFamily:"'Space Grotesk',sans-serif", color:"#F5C4B3", fontWeight:600, fontSize:12 }}>RT</span>
                    <span style={{ fontSize:9, color: resources.rescueTeam.busy?"#EF9F27":"#3a5070" }}>{resources.rescueTeam.busy?"ACTIVE":"STANDBY"}</span>
                  </div>
                  <div style={{ fontSize:10, color:"#3a5070", marginTop:4 }}>Pos: [{resources.rescueTeam.row},{resources.rescueTeam.col}]</div>
                </div>
                <div className="section-label" style={{ marginTop:8 }}>HOSPITALS</div>
                {resources.hospitals.map(h => (
                  <div key={h.id} className="victim-row">
                    <span style={{ color:"#9FE1CB", fontSize:11, fontFamily:"'Space Grotesk',sans-serif" }}>{h.name}</span>
                    <div style={{ fontSize:10, color:"#3a5070" }}>[{h.row},{h.col}]</div>
                  </div>
                ))}
                <div style={{ marginTop:8, fontSize:11, color:"#5a7090" }}>
                  🧰 Med Kits: <span style={{ color:"#EF9F27" }}>{resources.medKits}</span>
                </div>
              </div>
            )}

            {activeTab==="ml" && (
              <div>
                <div className="section-label">ML MODEL EVALUATION</div>
                <div style={{ fontSize:10, color: apiStatus === "online" ? "#1D9E75" : apiStatus === "connecting" ? "#EF9F27" : "#E24B4A", marginBottom:8 }}>
                  BACKEND: {apiStatus.toUpperCase()}
                </div>
                {mlMetrics ? (
                  <div>
                    {[["KNN (k=3)", mlMetrics.knn], ["Naive Bayes", mlMetrics.nb]].map(([name, m]) => (
                      <div key={name} className="victim-row" style={{ marginBottom:8 }}>
                        <div style={{ fontFamily:"'Space Grotesk',sans-serif", fontSize:12, color:"#c2d4f0", marginBottom:6 }}>{name}</div>
                        {[["Accuracy",m.accuracy],["Precision",m.precision],["Recall",m.recall],["F1 Score",m.f1]].map(([k,v])=>(
                          <div key={k} style={{ marginBottom:4 }}>
                            <div style={{ display:"flex", justifyContent:"space-between", fontSize:10, marginBottom:2 }}>
                              <span style={{ color:"#3a5070" }}>{k}</span>
                              <span style={{ color: v>0.8?"#1D9E75":v>0.6?"#EF9F27":"#E24B4A" }}>{pct(v)}</span>
                            </div>
                            <div className="bar">
                              <div className="bar-fill" style={{ width:`${v*100}%`, background: v>0.8?"#1D9E75":v>0.6?"#EF9F27":"#E24B4A" }}/>
                            </div>
                          </div>
                        ))}
                      </div>
                    ))}
                    <div className="section-label" style={{ marginTop:8 }}>VICTIM PREDICTIONS</div>
                    {mlVictimPredictions.length > 0 ? mlVictimPredictions.map(v => {
                      return (
                        <div key={v.id} style={{ fontSize:10, padding:"4px 0", borderBottom:"1px solid #0e1520" }}>
                          <span style={{ color: severityColor(v.severity), marginRight:8 }}>{v.name}</span>
                          <span style={{ color:"#3a5070" }}>KNN: </span>
                          <span style={{ color: v.knn.probability>0.5?"#1D9E75":"#E24B4A" }}>{pct(v.knn.probability)}</span>
                          <span style={{ color:"#3a5070", marginLeft:6 }}>NB: </span>
                          <span style={{ color: v.nb.probability>0.5?"#1D9E75":"#E24B4A" }}>{pct(v.nb.probability)}</span>
                        </div>
                      );
                    }) : (
                      <div style={{ fontSize:11, color:"#3a5070", padding:"6px 0" }}>No ML preview data available.</div>
                    )}
                    <div className="section-label" style={{ marginTop:10 }}>FUZZY LOGIC TEST (LIVE)</div>
                    {liveFuzzyTests.map(sample => {
                      const f = sample.fuzzy;
                      return (
                        <div key={sample.id} style={{ fontSize:10, padding:"3px 0", color:"#5a7090" }}>
                          <span style={{ color:"#c2d4f0", marginRight:6 }}>{sample.name}</span>
                          Risk: <span style={{ color: f.level==="HIGH"?"#E24B4A":f.level==="MEDIUM"?"#EF9F27":"#1D9E75" }}>{f.level}</span> ({f.riskScore})
                          <span style={{ color:"#2a3548", marginLeft:6 }}>FD:{sample.fireDist} CD:{sample.collapseDist} T:{sample.timeBlocked}</span>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <div style={{ fontSize:11, color:"#3a5070", textAlign:"center", paddingTop:20 }}>Run simulation to evaluate ML models</div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* CENTER - GRID */}
        <div style={{ flex:1, display:"flex", flexDirection:"column", alignItems:"center", justifyContent:"center", padding:"16px", background:"#080c14", position:"relative", overflow:"hidden" }}>
          {/* Grid */}
          <div style={{ border:"1px solid #141e28", borderRadius:6, overflow:"hidden", boxShadow:"0 0 40px #00000088" }}>
            {grid.map((row, r) => (
              <div key={r} style={{ display:"flex" }}>
                {row.map((_, c) => {
                  const cs = getCellStyle(r, c);
                  const isHovered = hoveredCell?.r===r&&hoveredCell?.c===c;
                  return (
                    <div key={c} className="cell"
                      style={{ width:44, height:44, background:cs.bg, border:`1px solid ${isHovered?"#378ADD":cs.border}`, display:"flex", alignItems:"center", justifyContent:"center", fontSize:cs.label.length>1?9:11, color:cs.labelColor, fontWeight:500, position:"relative", transition:"all 0.15s" }}
                      onMouseEnter={()=>setHoveredCell({r,c})}
                      onMouseLeave={()=>setHoveredCell(null)}>
                      {cs.label}
                    </div>
                  );
                })}
              </div>
            ))}
          </div>

          {/* Legend */}
          <div style={{ display:"flex", gap:12, marginTop:12, flexWrap:"wrap", justifyContent:"center" }}>
            {[
              { color:"#E24B4A", label:"Critical" }, { color:"#EF9F27", label:"Moderate" }, { color:"#639922", label:"Minor" },
              { color:"#185FA5", label:"Ambulance" }, { color:"#853b1f", label:"Rescue" }, { color:"#0f6e56", label:"Hospital" },
              { color:"#D85A30", label:"Fire" }, { color:"#888780", label:"Collapse" }, { color:"#7F77DD", label:"Path" },
              { color:"#2C2C2A", label:"Blocked" },
            ].map(({color,label}) => (
              <div key={label} style={{ display:"flex", alignItems:"center", gap:4, fontSize:10, color:"#5a7090" }}>
                <div style={{ width:8, height:8, background:color, borderRadius:1 }}/>
                {label}
              </div>
            ))}
          </div>

          {/* Hover tooltip */}
          {hoveredCell && (() => {
            const v = victims.find(x=>x.row===hoveredCell.r&&x.col===hoveredCell.c);
            const a = resources.ambulances.find(x=>x.row===hoveredCell.r&&x.col===hoveredCell.c);
            const h = resources.hospitals.find(x=>x.row===hoveredCell.r&&x.col===hoveredCell.c);
            if (!v && !a && !h) return null;
            const info = v ? `${v.name} | ${v.severity} | Survival: ${v.survivalProb!==null?pct(v.survivalProb):"?"}` : a ? `${a.name} | ${a.passengers.length}/${a.capacity} passengers` : h ? h.name : "";
            return (
              <div style={{ position:"absolute", bottom:70, left:"50%", transform:"translateX(-50%)", background:"#0e1a26", border:"1px solid #1a2a3a", borderRadius:4, padding:"5px 10px", fontSize:11, color:"#c2d4f0", whiteSpace:"nowrap", pointerEvents:"none", zIndex:10 }}>
                [{hoveredCell.r},{hoveredCell.c}] {info}
              </div>
            );
          })()}
        </div>

        {/* RIGHT PANEL - Logs */}
        <div style={{ width:260, borderLeft:"1px solid #141e28", display:"flex", flexDirection:"column", overflow:"hidden" }}>
          <div style={{ padding:"12px", borderBottom:"1px solid #141e28", display:"flex", justifyContent:"space-between", alignItems:"center" }}>
            <div className="section-label" style={{ margin:0 }}>DECISION LOG</div>
            <div style={{ fontSize:9, color:"#2a3548", background:"#0e1a26", padding:"2px 6px", borderRadius:2 }}>{logs.length}</div>
          </div>
          <div className="scrollable" style={{ flex:1, padding:"8px" }}>
            {logs.map(log => (
              <div key={log.id} className="log-item" style={{
                borderColor: log.type==="success"?"#1D9E75":log.type==="warning"?"#EF9F27":log.type==="error"?"#E24B4A":"#185FA5",
                background: log.type==="success"?"#041208":log.type==="warning"?"#120c02":log.type==="error"?"#120406":"#040c18",
                color: log.type==="success"?"#5DCAA5":log.type==="warning"?"#EF9F27":log.type==="error"?"#F09595":"#85B7EB",
              }}>
                <span style={{ color:"#2a3548", marginRight:4 }}>t{log.time}</span>{log.msg}
              </div>
            ))}
            {logs.length === 0 && <div style={{ fontSize:11, color:"#2a3548", textAlign:"center", paddingTop:20 }}>Simulation not started</div>}
          </div>

          {/* Quick stats footer */}
          <div style={{ borderTop:"1px solid #141e28", padding:"10px 12px" }}>
            <div className="section-label">STATUS SUMMARY</div>
            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:4 }}>
              {[
                { label:"Rescued", val: victims.filter(v=>v.rescued).length, color:"#1D9E75" },
                { label:"Alive", val: victims.filter(v=>v.alive&&!v.rescued).length, color:"#EF9F27" },
                { label:"A1 cap", val: `${resources.ambulances[0].passengers.length}/2`, color:"#85B7EB" },
                { label:"A2 cap", val: `${resources.ambulances[1].passengers.length}/2`, color:"#85B7EB" },
              ].map(s=>(
                <div key={s.label} style={{ fontSize:10 }}>
                  <span style={{ color:"#3a5070" }}>{s.label}: </span>
                  <span style={{ color:s.color, fontFamily:"'Space Grotesk',sans-serif", fontWeight:600 }}>{s.val}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
