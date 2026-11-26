import rawCsv from "../data/global_disaster_response_2018_2024.csv?raw";

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const toNum = (value, fallback = 0) => {
  const n = Number(String(value).trim());
  return Number.isFinite(n) ? n : fallback;
};
const pct = (value, digits = 2) => `${(value * 100).toFixed(digits)}%`;

const parseCsv = (text) => {
  const lines = text.trim().split(/\r?\n/);
  const headers = lines.shift().split(",");
  return lines.map((line) => {
    const values = line.split(",");
    const row = {};
    headers.forEach((header, i) => {
      row[header] = values[i] ?? "";
    });
    return {
      date: row.date,
      year: Number(String(row.date).slice(0, 4)) || 0,
      country: row.country,
      disasterType: row.disaster_type,
      severityIndex: toNum(row.severity_index),
      casualties: toNum(row.casualties),
      economicLossUsd: toNum(row.economic_loss_usd),
      responseTimeHours: toNum(row.response_time_hours),
      aidAmountUsd: toNum(row.aid_amount_usd),
      responseEfficiencyScore: toNum(row.response_efficiency_score),
      recoveryDays: toNum(row.recovery_days),
      latitude: toNum(row.latitude),
      longitude: toNum(row.longitude),
    };
  });
};

const median = (values) => {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

const percentile = (values, p) => {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] * (hi - idx) + sorted[hi] * (idx - lo);
};

const mean = (values) => values.reduce((sum, v) => sum + v, 0) / (values.length || 1);

const getRanges = (records) => {
  const fields = ["severityIndex", "casualties", "economicLossUsd", "responseTimeHours", "aidAmountUsd", "responseEfficiencyScore", "recoveryDays"];
  return fields.reduce((acc, field) => {
    const values = records.map((r) => r[field]);
    acc[field] = { min: Math.min(...values), max: Math.max(...values) };
    return acc;
  }, {});
};

const normalize = (value, range) => {
  if (!range || range.max === range.min) return 0;
  return (value - range.min) / (range.max - range.min);
};

const riskScoreForRecord = (record, ranges) => {
  const severity = normalize(record.severityIndex, ranges.severityIndex);
  const casualties = normalize(record.casualties, ranges.casualties);
  const responseTime = normalize(record.responseTimeHours, ranges.responseTimeHours);
  const recovery = normalize(record.recoveryDays, ranges.recoveryDays);
  const loss = normalize(record.economicLossUsd, ranges.economicLossUsd);
  const aid = normalize(record.aidAmountUsd, ranges.aidAmountUsd);
  const efficiency = normalize(record.responseEfficiencyScore, ranges.responseEfficiencyScore);

  const score =
    severity * 0.28 +
    casualties * 0.26 +
    responseTime * 0.16 +
    recovery * 0.12 +
    loss * 0.10 -
    efficiency * 0.12 -
    aid * 0.06;

  return clamp(score, 0, 1);
};

const featuresForRecord = (record) => [
  record.severityIndex,
  record.casualties,
  record.economicLossUsd,
  record.responseTimeHours,
  record.aidAmountUsd,
  record.responseEfficiencyScore,
  record.recoveryDays,
];

const euclidean = (a, b, ranges) => {
  const fields = ["severityIndex", "casualties", "economicLossUsd", "responseTimeHours", "aidAmountUsd", "responseEfficiencyScore", "recoveryDays"];
  return Math.sqrt(fields.reduce((sum, field, idx) => {
    const ra = normalize(a[idx], ranges[field]);
    const rb = normalize(b[idx], ranges[field]);
    return sum + Math.pow(ra - rb, 2);
  }, 0));
};

const gaussian = (x, values) => {
  const mu = mean(values);
  const variance = mean(values.map((v) => Math.pow(v - mu, 2))) + 0.0001;
  return Math.exp(-Math.pow(x - mu, 2) / (2 * variance)) / Math.sqrt(2 * Math.PI * variance);
};

const predictKNN = (sample, training, ranges, k = 5) => {
  const distances = training
    .map((item) => ({ dist: euclidean(sample.features, item.features, ranges), label: item.label }))
    .sort((a, b) => a.dist - b.dist)
    .slice(0, k);
  const avg = distances.reduce((sum, item) => sum + item.label, 0) / (distances.length || 1);
  return avg >= 0.5 ? 1 : 0;
};

const predictNaiveBayes = (sample, training) => {
  const classes = [0, 1];
  const classStats = classes.map((label) => {
    const rows = training.filter((item) => item.label === label);
    return {
      label,
      prior: rows.length / (training.length || 1),
      cols: rows[0]?.features.map((_, idx) => rows.map((r) => r.features[idx])) ?? [],
    };
  });

  const scores = classStats.map((cls) => {
    let logP = Math.log(cls.prior + 1e-12);
    sample.features.forEach((value, idx) => {
      logP += Math.log(gaussian(value, cls.cols[idx] || [value]) + 1e-12);
    });
    return { label: cls.label, logP };
  });

  return scores.sort((a, b) => b.logP - a.logP)[0].label;
};

const buildConfusion = () => ({ tp: 0, fp: 0, fn: 0, tn: 0 });

const calcMetrics = (confusion) => {
  const safe = (a, b) => (b === 0 ? 0 : a / b);
  const accuracy = safe(confusion.tp + confusion.tn, confusion.tp + confusion.tn + confusion.fp + confusion.fn);
  const precision = safe(confusion.tp, confusion.tp + confusion.fp);
  const recall = safe(confusion.tp, confusion.tp + confusion.fn);
  const f1 = safe(2 * precision * recall, precision + recall);
  return { accuracy, precision, recall, f1 };
};

const sampledRecords = (records, max = 700) => {
  const step = Math.max(1, Math.floor(records.length / max));
  return records.filter((_, index) => index % step === 0).slice(0, max);
};

const buildAnalytics = (records) => {
  const ranges = getRanges(records);
  const scored = records.map((record) => ({
    ...record,
    riskScore: riskScoreForRecord(record, ranges),
  }));

  const riskThresholdLow = percentile(scored.map((r) => r.riskScore), 0.33);
  const riskThresholdHigh = percentile(scored.map((r) => r.riskScore), 0.66);

  const typeMap = new Map();
  const countryMap = new Map();
  const yearMap = new Map();
  const riskBuckets = { LOW: 0, MEDIUM: 0, HIGH: 0 };

  scored.forEach((record) => {
    typeMap.set(record.disasterType, (typeMap.get(record.disasterType) ?? 0) + 1);
    countryMap.set(record.country, (countryMap.get(record.country) ?? 0) + 1);
    yearMap.set(record.year, (yearMap.get(record.year) ?? 0) + 1);
    if (record.riskScore < riskThresholdLow) riskBuckets.LOW++;
    else if (record.riskScore < riskThresholdHigh) riskBuckets.MEDIUM++;
    else riskBuckets.HIGH++;
  });

  const topTypes = [...typeMap.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6)
    .map(([label, value]) => ({ label, value }));

  const topCountries = [...countryMap.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6)
    .map(([label, value]) => ({ label, value }));

  const yearlySeries = [...yearMap.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([year, value]) => ({ year, value }));

  const averages = {
    severityIndex: mean(scored.map((r) => r.severityIndex)),
    casualties: mean(scored.map((r) => r.casualties)),
    responseTimeHours: mean(scored.map((r) => r.responseTimeHours)),
    aidAmountUsd: mean(scored.map((r) => r.aidAmountUsd)),
    responseEfficiencyScore: mean(scored.map((r) => r.responseEfficiencyScore)),
    recoveryDays: mean(scored.map((r) => r.recoveryDays)),
  };

  return {
    totalRecords: scored.length,
    averages,
    topTypes,
    topCountries,
    yearlySeries,
    riskBuckets,
    riskThresholdLow,
    riskThresholdHigh,
    scored,
    ranges,
  };
};

const evaluateModels = (records, ranges, scored) => {
  const dataset = sampledRecords(
    scored.map((record) => ({
      features: featuresForRecord(record),
      label: record.riskScore >= percentile(scored.map((r) => r.riskScore), 0.5) ? 1 : 0,
    })),
    700
  );

  const splitIndex = Math.max(1, Math.floor(dataset.length * 0.75));
  const training = dataset.slice(0, splitIndex);
  const testing = dataset.slice(splitIndex);

  const knn = buildConfusion();
  const nb = buildConfusion();

  testing.forEach((sample) => {
    const knnPred = predictKNN(sample, training, ranges, 5);
    const nbPred = predictNaiveBayes(sample, training);
    if (knnPred === 1 && sample.label === 1) knn.tp++;
    else if (knnPred === 1 && sample.label === 0) knn.fp++;
    else if (knnPred === 0 && sample.label === 1) knn.fn++;
    else knn.tn++;

    if (nbPred === 1 && sample.label === 1) nb.tp++;
    else if (nbPred === 1 && sample.label === 0) nb.fp++;
    else if (nbPred === 0 && sample.label === 1) nb.fn++;
    else nb.tn++;
  });

  return {
    knn: calcMetrics(knn),
    nb: calcMetrics(nb),
  };
};

const records = parseCsv(rawCsv);
const analytics = buildAnalytics(records);
const modelEvaluation = evaluateModels(records, analytics.ranges, analytics.scored);

const disasterCategory = (type) => {
  const lower = String(type).toLowerCase();
  if (lower.includes("wildfire") || lower.includes("fire")) return "fire";
  if (lower.includes("heat")) return "heat";
  if (lower.includes("flood") || lower.includes("storm") || lower.includes("hurricane") || lower.includes("surge")) return "water";
  if (lower.includes("earthquake") || lower.includes("landslide") || lower.includes("eruption") || lower.includes("tornado")) return "ground";
  return "mixed";
};

export const createSimulationScenario = () => {
  const record = records[Math.floor(Math.random() * records.length)];
  const riskScore = riskScoreForRecord(record, analytics.ranges);
  const category = disasterCategory(record.disasterType);

  const fireBias = category === "fire" ? 0.18 : category === "heat" ? 0.12 : category === "ground" ? 0.08 : 0.05;
  const blockageChance = clamp(0.08 + (record.responseTimeHours / 50) + (record.recoveryDays / 200), 0.08, 0.55);
  const fireSpreadChance = clamp(0.05 + riskScore * 0.35 + fireBias, 0.08, 0.65);
  const victimSpawnChance = clamp(0.12 + (record.casualties / 320) + (1 - record.responseEfficiencyScore / 100) * 0.25, 0.12, 0.75);
  const eventInterval = record.responseTimeHours > 20 ? 10 : record.responseTimeHours > 10 ? 12 : 15;
  const ambulanceSpeed = clamp(1 - (record.responseTimeHours / 100), 0.45, 1);

  return {
    disasterType: record.disasterType,
    country: record.country,
    severityIndex: record.severityIndex,
    casualties: record.casualties,
    responseTimeHours: record.responseTimeHours,
    responseEfficiencyScore: record.responseEfficiencyScore,
    recoveryDays: record.recoveryDays,
    riskScore: Math.round(riskScore * 100) / 100,
    riskLevel: riskScore > analytics.riskThresholdHigh ? "HIGH" : riskScore > analytics.riskThresholdLow ? "MEDIUM" : "LOW",
    blockageChance: Math.round(blockageChance * 100) / 100,
    fireSpreadChance: Math.round(fireSpreadChance * 100) / 100,
    victimSpawnChance: Math.round(victimSpawnChance * 100) / 100,
    eventInterval,
    ambulanceSpeed: Math.round(ambulanceSpeed * 100) / 100,
  };
};

export const DATASET_ANALYTICS = analytics;
export const DATASET_MODEL_EVALUATION = modelEvaluation;
export const DATASET_RECORDS = records;
export const formatPct = pct;
