// ============================================================
// ML MODELS (KNN + NAIVE BAYES)
// ============================================================
const TRAINING_DATA = [
  {features:[3,1,10,60],label:0},{features:[3,2,8,45],label:0},{features:[3,1,12,62],label:0},
  {features:[2,3,4,33],label:1},{features:[2,4,3,28],label:1},{features:[1,5,1,19],label:1},
  {features:[3,3,6,55],label:1},{features:[2,2,5,40],label:1},{features:[3,1,15,70],label:0},
  {features:[1,4,2,22],label:1},{features:[2,3,3,35],label:1},{features:[3,2,9,58],label:0},
  {features:[1,5,1,25],label:1},{features:[2,4,4,30],label:1},{features:[3,1,11,65],label:0},
  {features:[2,3,6,42],label:1},{features:[3,2,7,50],label:0},{features:[1,5,2,20],label:1},
];

const normalize = (val, min, max) => max === min ? 0 : (val - min) / (max - min);

export const knnPredict = (victim, k=3) => {
  const safeVictim = victim ?? { severityScore: 1, vitalScore: 1, timeTrapped: 1, age: 18 };
  const feats = [safeVictim.severityScore, safeVictim.vitalScore, safeVictim.timeTrapped, safeVictim.age];
  const dists = TRAINING_DATA.map(d => {
    const dist = Math.sqrt(d.features.reduce((s,f,i)=>{
      const mins = [1,1,1,18], maxs = [3,5,15,70];
      return s + Math.pow(normalize(f,mins[i],maxs[i]) - normalize(feats[i],mins[i],maxs[i]), 2);
    }, 0));
    return { dist, label: d.label };
  }).sort((a,b)=>a.dist-b.dist).slice(0,k);
  const votes = dists.reduce((s,d)=>s+d.label,0);
  return { model: "KNN", probability: votes/k, prediction: votes > k/2 ? "WILL SURVIVE" : "CRITICAL RISK" };
};

export const naiveBayesPredict = (victim) => {
  try {
    const safeVictim = victim ?? { severityScore: 1, vitalScore: 1, timeTrapped: 1, age: 18 };
    const survivorData = TRAINING_DATA.filter(d=>d.label===1);
    const nonSurvivorData = TRAINING_DATA.filter(d=>d.label===0);
    const pSurvivor = survivorData.length / TRAINING_DATA.length;
    const pNonSurvivor = 1 - pSurvivor;
    const feats = [safeVictim.severityScore, safeVictim.vitalScore, safeVictim.timeTrapped, safeVictim.age];
    const gaussianProb = (x, data, idx) => {
      const vals = data.map(d=>d.features[idx]);
      const mean = vals.reduce((s,v)=>s+v,0)/vals.length;
      const variance = vals.reduce((s,v)=>s+Math.pow(v-mean,2),0)/vals.length + 0.001;
      return Math.exp(-Math.pow(x-mean,2)/(2*variance)) / Math.sqrt(2*Math.PI*variance);
    };
    let lS = Math.log(pSurvivor), lNS = Math.log(pNonSurvivor);
    feats.forEach((f,i) => {
      lS += Math.log(gaussianProb(f, survivorData, i) + 1e-10);
      lNS += Math.log(gaussianProb(f, nonSurvivorData, i) + 1e-10);
    });
    const prob = Math.exp(lS) / (Math.exp(lS) + Math.exp(lNS));
    return { model: "Naive Bayes", probability: Math.min(0.99, Math.max(0.01, prob)), prediction: prob > 0.5 ? "WILL SURVIVE" : "CRITICAL RISK" };
  } catch {
    return { model: "Naive Bayes", probability: 0.5, prediction: "UNKNOWN" };
  }
};

export const mlEvaluate = () => {
  try {
    let knnTP=0,knnFP=0,knnFN=0,knnTN=0;
    let nbTP=0,nbFP=0,nbFN=0,nbTN=0;
    TRAINING_DATA.forEach(d => {
      const v = { severityScore:d.features[0], vitalScore:d.features[1], timeTrapped:d.features[2], age:d.features[3] };
      const knnR = knnPredict(v,3).probability > 0.5 ? 1 : 0;
      const nbR = naiveBayesPredict(v).probability > 0.5 ? 1 : 0;
      if (knnR===1&&d.label===1) knnTP++; else if (knnR===1&&d.label===0) knnFP++;
      else if (knnR===0&&d.label===1) knnFN++; else knnTN++;
      if (nbR===1&&d.label===1) nbTP++; else if (nbR===1&&d.label===0) nbFP++;
      else if (nbR===0&&d.label===1) nbFN++; else nbTN++;
    });
    const safe = (a,b) => b===0 ? 0 : a/b;
    return {
      knn: { accuracy: safe(knnTP+knnTN, TRAINING_DATA.length), precision: safe(knnTP, knnTP+knnFP), recall: safe(knnTP, knnTP+knnFN), f1: safe(2*knnTP, 2*knnTP+knnFP+knnFN) },
      nb:  { accuracy: safe(nbTP+nbTN, TRAINING_DATA.length), precision: safe(nbTP, nbTP+nbFP), recall: safe(nbTP, nbTP+nbFN), f1: safe(2*nbTP, 2*nbTP+nbFP+nbFN) }
    };
  } catch {
    return {
      knn: { accuracy: 0, precision: 0, recall: 0, f1: 0 },
      nb: { accuracy: 0, precision: 0, recall: 0, f1: 0 }
    };
  }
};