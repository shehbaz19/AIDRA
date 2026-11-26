# AIDRA

## Adaptive Intelligent Disaster Response Agent

**An AI-based disaster rescue and response simulation system**

AIDRA is an interactive React and Python project that simulates emergency response in a dynamic 12 x 12 disaster environment. It combines pathfinding, victim prioritization, constraint-based resource allocation, fuzzy risk evaluation, and machine learning to coordinate ambulances and rescue teams.

The interface visualizes roads, walls, fire zones, collapse zones, victims, ambulances, hospitals, blocked routes, rescue paths, and live simulation decisions.

> [!NOTE]
> AIDRA is an academic simulation project. Its predictions and decisions are for learning and demonstration only, not real emergency operations.

---

## Features

- Interactive 12 x 12 disaster grid
- Randomly generated victims and emergency resources
- Victim severity levels: critical, moderate, and minor
- BFS, DFS, Greedy Best-First Search, and A* pathfinding
- Live algorithm comparison for explored nodes, path length, and execution time
- Victim urgency ranking
- CSP-style ambulance and rescue-team allocation
- Fuzzy environmental and time-based risk analysis
- Dynamic road blocking and route replanning
- Hospital delivery and rescue simulation metrics
- Frontend machine-learning fallback plus an optional Flask ML API
- Dataset analytics and generated evaluation plots
- An error boundary for graceful React render failures

---

## How the System Works

1. The application creates a randomized disaster grid with victims, ambulances, a rescue team, hospitals, fire zones, collapsed areas, and walls.
2. Active victims are prioritized using severity, survival probability, fuzzy risk, and time trapped.
3. `cspAllocate` assigns victims to ambulances or the rescue team according to severity and resource capacity.
4. The selected pathfinding algorithm routes each resource toward its assigned victim.
5. Ambulances collect victims and then route them to the nearest reachable hospital.
6. Every 15 simulation steps, a road may become blocked.
7. The system clears affected routes and recalculates destinations.
8. The interface updates saved-victim counts, steps, risk exposure, resource utilization, logs, and status summaries.

---

## AI and Algorithms

### Pathfinding

The project implements four algorithms in `src/utils/pathfinding.js`:

| Algorithm | Behavior |
| --- | --- |
| BFS | Searches evenly level by level and finds a shortest unweighted path. |
| DFS | Explores deep branches before backtracking. |
| Greedy Best-First | Prioritizes the cell closest to the destination. |
| A* | Uses `f(n) = g(n) + h(n)` and penalizes fire and collapsed terrain. |

A* movement costs are:

- Normal road: `1`
- Collapsed area: `3`
- Fire zone: `5`
- Wall or dynamically blocked road: unavailable

The default heuristic is Manhattan distance.

### Victim Prioritization

The priority score in `src/utils/priority.js` combines:

```text
Severity x 40%
+ (1 - average survival probability) x 30%
+ Fuzzy risk score x 20%
+ (time trapped / 15) x 10%
```

The resulting urgency value is sorted from highest to lowest.

### Constraint-Based Resource Allocation

The CSP module in `src/utils/csp.js`:

- Processes the highest-severity victims first
- Uses most-constrained-first ordering for equal severity
- Assigns critical and moderate victims to available ambulances
- Respects ambulance capacities
- Uses the rescue team for eligible assignments
- Returns queued victims when no resource is currently available

### Fuzzy Risk Evaluation

`src/utils/fuzzy.js` evaluates:

- Distance from the nearest fire zone
- Distance from the nearest collapsed area
- Victim time trapped

It produces a normalized risk score and a `LOW`, `MEDIUM`, or `HIGH` label.

### Machine Learning

The project provides both:

1. A JavaScript KNN and Gaussian Naive Bayes fallback for immediate browser-side predictions.
2. A Python/scikit-learn training pipeline and Flask API using serialized `.joblib` models.

The Python pipeline creates a binary `high_risk` target from a composite risk score:

```text
0.28 x severity index
+ 0.24 x casualties
+ 0.14 x economic loss
+ 0.16 x response time
+ 0.10 x recovery days
- 0.10 x response efficiency
- 0.08 x aid amount
```

The training script uses 80% training and 20% testing data and evaluates:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

The included 50,000-row training summary reports:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| KNN | 93.47% | 95.29% | 91.46% | 93.34% | 98.48% |
| Naive Bayes | 88.89% | 86.53% | 92.12% | 89.24% | 95.94% |

These results depend on the included dataset and retraining configuration.

---

## Dataset

The application includes `src/data/global_disaster_response_2018_2024.csv`, containing 50,000 records and 2018-2024 disaster response data.

Key columns:

- `date`
- `country`
- `disaster_type`
- `severity_index`
- `casualties`
- `economic_loss_usd`
- `response_time_hours`
- `aid_amount_usd`
- `response_efficiency_score`
- `recovery_days`
- `latitude`
- `longitude`

The frontend parses the CSV directly for local analytics and scenario generation. The Python API also reads the same dataset for summary and prediction endpoints.

---

## Graphical Interface

The React interface contains:

- **Simulation tab:** performance metrics, algorithm comparison, and CSP assignments
- **Victims tab:** priority queue, severity, urgency, survival probability, and fuzzy risk
- **Resources tab:** ambulance positions and capacities, rescue team status, and hospitals
- **ML tab:** model metrics, live victim predictions, backend status, and fuzzy test results
- **Decision log:** timestamped rescue, block, routing, pickup, and delivery events
- **Grid legend:** victims, emergency units, hospitals, hazards, paths, walls, and blocked roads

---

## Technology Stack

| Area | Technology |
| --- | --- |
| Frontend | React 19 |
| Build tool | Vite 8 |
| Styling | CSS and inline React styles |
| Pathfinding | JavaScript |
| Dataset processing | JavaScript CSV parsing and Pandas |
| Machine learning | scikit-learn |
| Numeric processing | NumPy |
| Model storage | Joblib |
| Backend API | Flask and Flask-CORS |
| Chart generation | Matplotlib |
| Project language | JavaScript and Python |

---

## Project Structure

```text
Ai_Project_AIDRA_SHEHBAZ092/
├── ml_training/
│   ├── api.py
│   ├── train_disaster_models.py
│   └── artifacts/
│       ├── training_summary.json
│       ├── models/
│       │   ├── knn_risk_model.joblib
│       │   └── naive_bayes_risk_model.joblib
│       └── plots/
│           ├── confusion_matrices.png
│           ├── model_metrics_comparison.png
│           ├── risk_distribution.png
│           └── top_disaster_types.png
├── public/
│   ├── favicon.svg
│   └── icons.svg
├── src/
│   ├── assets/
│   ├── data/
│   │   ├── global_disaster_response_2018_2024.csv
│   │   └── trained_model_summary.json
│   ├── utils/
│   │   ├── constants.js
│   │   ├── csp.js
│   │   ├── disasterDataset.js
│   │   ├── fuzzy.js
│   │   ├── ml.js
│   │   ├── pathfinding.js
│   │   └── priority.js
│   ├── AIDRA.jsx
│   ├── ErrorBoundary.jsx
│   ├── index.css
│   └── main.jsx
├── video/
│   └── Recording 2026-05-10 214525.mp4
├── index.html
├── package.json
├── requirements.txt
├── vite.config.js
├── eslint.config.js
└── README.md
```

---

## Installation

### Prerequisites

- Node.js 20.19+ or 22.12+
- npm
- Python 3.10 or newer
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/shehbaz19/Ai_Project_AIDRA_SHEHBAZ092.git
cd Ai_Project_AIDRA_SHEHBAZ092
```

### 2. Install Frontend Dependencies

```bash
npm install
```

### 3. Create a Python Environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the Project

### Start the Frontend

From the repository root:

```bash
npm run dev
```

Open the URL shown by Vite, normally:

```text
http://localhost:5173
```

The frontend has a built-in JavaScript ML fallback, so it can run without the Flask server.

### Start the Flask ML API

In a separate activated Python environment:

```bash
python ml_training/api.py
```

The API runs at:

```text
http://127.0.0.1:5000
```

Start the Flask API before opening the ML tab if you want live predictions from the trained Python models.

### Train or Retrain the Models

```bash
python ml_training/train_disaster_models.py
```

This script reads the CSV dataset and regenerates:

- `ml_training/artifacts/models/knn_risk_model.joblib`
- `ml_training/artifacts/models/naive_bayes_risk_model.joblib`
- `ml_training/artifacts/training_summary.json`
- Charts in `ml_training/artifacts/plots/`

---

## Flask API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/health` | API health check |
| GET | `/api/summary` | Training metrics and dataset analytics |
| POST | `/api/predict` | Predict for one victim payload |
| POST | `/api/predict-batch` | Predict for a batch of victims |

Example health check:

```bash
curl http://127.0.0.1:5000/api/health
```

Example prediction payload:

```bash
curl -X POST http://127.0.0.1:5000/api/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"severity_index\":3,\"casualties\":50,\"economic_loss_usd\":1000000,\"response_time_hours\":10,\"aid_amount_usd\":100000,\"response_efficiency_score\":80,\"recovery_days\":30,\"disaster_type\":\"Wildfire\",\"country\":\"India\"}"
```

---

## Build and Validation

Create a production build:

```bash
npm run build
```

Run the ESLint configuration:

```bash
npm run lint
```

Preview the production build:

```bash
npm run preview
```

---

## Demo

A project recording is available at:

`video/Recording 2026-05-10 214525.mp4`
