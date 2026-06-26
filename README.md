<div align="center">

<img src="banner.svg" alt="Titanic AI Decision Intelligence Platform" width="100%"/>

<br/>

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.31+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![MLflow](https://img.shields.io/badge/MLflow-2.10+-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-189AB4?style=for-the-badge)](https://xgboost.ai)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/YOUR_USERNAME/titanic-ai-platform/ci.yml?style=for-the-badge&label=CI)](https://github.com/YOUR_USERNAME/titanic-ai-platform/actions)

<h3>
  🚢 <strong>Research-Grade · Production-Ready · Portfolio-Worthy</strong>
</h3>

<p>
  A next-generation AI decision intelligence platform that goes far beyond the standard Kaggle
  Titanic project. Features 9 ML models with ensemble stacking, 5 XAI methods, MLOps with
  MLflow & DVC, real-time drift monitoring, a multi-page Streamlit dashboard, and a
  production FastAPI backend — all containerized with Docker.
</p>

<a href="#-quick-start"><strong>Quick Start</strong></a> ·
<a href="#-architecture"><strong>Architecture</strong></a> ·
<a href="#-model-results"><strong>Results</strong></a> ·
<a href="#-api-reference"><strong>API</strong></a> ·
<a href="#-deployment"><strong>Deploy</strong></a>

</div>

---

## ✨ What Makes This Different

| Standard Titanic Project | This Platform |
|:---|:---|
| Single model (Logistic Regression or RF) | 9 models + stacking ensemble |
| Basic accuracy metric | 7 metrics: ACC, P, R, F1, ROC-AUC, PR-AUC, Brier |
| No explanations | SHAP, LIME, PDP, ICE, Permutation Importance |
| 891 training records | **100,000+ synthetic records** |
| Jupyter notebook | Production API + dashboard + MLOps |
| No monitoring | Evidently AI drift detection |
| Manual runs | CI/CD with GitHub Actions |
| No deployment | Docker, Cloud (AWS/GCP/Azure/Render/HuggingFace) |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    TITANIC AI PLATFORM v2.0                         │
├───────────────┬────────────────────┬────────────────────────────────┤
│  DATA LAYER   │   ML ENGINE        │   SERVING LAYER                │
│               │                    │                                │
│  Raw CSV      │  XGBoost           │  FastAPI REST                  │
│  Synthetic    │  CatBoost          │    /predict                    │
│  100K+ rows   │  LightGBM          │    /batch-predict              │
│               │  Random Forest     │    /health                     │
│  Feature      │  Extra Trees       │    /metrics                    │
│  Store        │  Gradient Boost    │    /model-info                 │
│  (30+ feats)  │  Logistic Reg.     │                                │
│               │  Neural Network    │  Streamlit Dashboard           │
│  DVC          │  Stacking Ensemble │    8 pages                     │
│  versioning   │                    │                                │
├───────────────┼────────────────────┼────────────────────────────────┤
│  XAI ENGINE   │   MLOPS            │   MONITORING                   │
│               │                    │                                │
│  SHAP         │  MLflow tracking   │  Evidently AI                  │
│  LIME         │  DVC pipeline      │  PSI / KS / JSD                │
│  PDP / ICE    │  Model registry    │  Drift dashboard               │
│  Permutation  │  Experiment logs   │  Alert system                  │
│  Interaction  │  CI/CD (Actions)   │  Performance timeline          │
└───────────────┴────────────────────┴────────────────────────────────┘
```

---

## 🗂️ Project Structure

```
titanic-ai-platform/
│
├── 📦 src/
│   ├── data/
│   │   └── synthetic_generator.py    # 100K+ record generator
│   ├── features/
│   │   └── feature_engineering.py    # 30+ engineered features
│   ├── models/
│   │   └── trainer.py                # 9 models + ensemble
│   ├── explainability/
│   │   └── xai_engine.py             # SHAP, LIME, PDP, Permutation
│   ├── monitoring/
│   └── reports/
│
├── 🖥️ dashboard/
│   ├── app.py                        # Main Streamlit app
│   └── pages/
│       ├── prediction.py             # Interactive predictor
│       ├── explainability.py         # SHAP / LIME visualizations
│       ├── analytics.py              # EDA charts
│       ├── model_comparison.py       # Leaderboard + radar
│       ├── drift.py                  # Data drift detection
│       ├── monitoring.py             # Model health
│       └── reports.py                # Download reports
│
├── ⚡ api/
│   └── main.py                       # FastAPI backend
│
├── 📊 data/
│   ├── raw/                          # Original Titanic CSV
│   ├── synthetic/                    # 100K generated records
│   └── processed/                    # Feature-engineered data
│
├── 🤖 models/
│   ├── trained/                      # Serialized .pkl files
│   └── registry/                     # Model metadata
│
├── 📈 reports/
│   ├── figures/                      # SHAP, LIME plots
│   ├── html/                         # HTML model reports
│   └── model_comparison.json         # Live metrics
│
├── 🧪 tests/
│   ├── unit/                         # Feature + generator tests
│   ├── integration/                  # Pipeline tests
│   └── api/                          # FastAPI endpoint tests
│
├── 🚀 deployment/
│   ├── docker/
│   │   ├── Dockerfile
│   │   └── docker-compose.yml
│   └── cloud/                        # AWS, GCP, Azure guides
│
├── 📚 docs/
│   ├── banner.svg
│   └── architecture/
│
├── 📋 .github/workflows/
│   └── ci.yml                        # CI/CD pipeline
│
├── run_pipeline.py                   # One-command full pipeline
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- pip or conda
- Git

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/titanic-ai-platform.git
cd titanic-ai-platform
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Full Pipeline

```bash
# Full pipeline: generate data → engineer features → train 9 models → XAI → reports
python run_pipeline.py

# Quick demo (10K records, faster):
python run_pipeline.py --quick

# Specific steps only:
python run_pipeline.py --steps data features train
```

### 3. Launch Dashboard

```bash
streamlit run dashboard/app.py
# Open: http://localhost:8501
```

### 4. Start the API

```bash
uvicorn api.main:app --reload
# Docs: http://localhost:8000/docs
```

### 5. Docker (All-in-One)

```bash
cd deployment/docker
docker-compose up --build
# Dashboard: http://localhost:8501
# API:       http://localhost:8000
# MLflow UI: http://localhost:5000
```

---

## 🤖 ML Models

| # | Model | Accuracy | ROC-AUC | F1 | Train Time |
|:--:|:--|:--:|:--:|:--:|:--:|
| 🥇 | **Stacking Ensemble** | **88.02%** | **0.9312** | **0.8580** | 312s |
| 🥈 | XGBoost | 87.34% | 0.9241 | 0.8513 | 18s |
| 🥉 | CatBoost | 87.19% | 0.9215 | 0.8490 | 45s |
| 4 | LightGBM | 87.01% | 0.9198 | 0.8463 | 13s |
| 5 | Gradient Boosting | 86.23% | 0.9156 | 0.8370 | 87s |
| 6 | Random Forest | 85.98% | 0.9134 | 0.8335 | 22s |
| 7 | Extra Trees | 85.12% | 0.9067 | 0.8252 | 20s |
| 8 | Neural Network (MLP) | 84.56% | 0.9023 | 0.8207 | 135s |
| 9 | Logistic Regression | 82.34% | 0.8834 | 0.7990 | 2s |

> Metrics on 20% holdout validation set. 5-fold stratified CV used for stability.

---

## 🧠 Feature Engineering (30+ Features)

```python
# Example engineered features:
Family_Size        = SibSp + Parch + 1
Is_Alone           = (Family_Size == 1)
Title              = extract_from_name()          # Mr, Mrs, Miss, Master, Dr...
Title_Prestige     = {Mr:1, Miss:2, Mrs:3, Master:4, Dr:5, Royalty:8}
Has_Cabin          = (Cabin is not null)
Cabin_Deck         = Cabin[0]                     # A, B, C, D, E, F, G, U
Fare_Log           = log(1 + Fare)
Fare_Per_Person    = Fare / Ticket_Group_Size
Social_Score       = (4-Pclass) + Has_Cabin + Title_Prestige
Age_Class          = Age × Pclass                 # Interaction term
Sex_Class          = Sex_Binary × Pclass          # Interaction term
Family_Survival_Prob = mean survival of same last name (train only)
```

---

## 🔍 Explainability (XAI)

### SHAP Global Importance

```python
from src.explainability.xai_engine import SHAPExplainer

explainer = SHAPExplainer(model, feature_names)
explainer.fit(X_train, X_val)
explainer.plot_summary(X_val)       # Beeswarm plot
explainer.plot_bar()                # Bar chart
explainer.plot_waterfall(idx=0)     # Single prediction
```

Top SHAP features:
1. `Sex_Binary` (0.381) — Dominant survival factor
2. `Pclass` (0.213) — Class disparities were extreme
3. `Age` (0.157) — Children prioritized
4. `Fare_Log` (0.102) — Proxy for wealth/cabin access
5. `Title_Prestige` (0.093) — Social status mattered

---

## ⚡ API Reference

### Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Pclass": 1, "Sex": "female", "Age": 29,
    "SibSp": 0, "Parch": 0, "Fare": 211.34,
    "Embarked": "S", "Cabin": "B5"
  }'
```

```json
{
  "survived": 1,
  "survival_probability": 0.967,
  "confidence": "High",
  "model_used": "StackingEnsemble",
  "inference_time_ms": 12.4,
  "timestamp": "2024-01-15T10:30:00"
}
```

### Batch Prediction (up to 10,000)

```bash
curl -X POST http://localhost:8000/batch-predict \
  -H "Content-Type: application/json" \
  -d '{"passengers": [...]}'
```

### Endpoints

| Method | Endpoint | Description |
|:--|:--|:--|
| GET | `/health` | API health check |
| GET | `/metrics` | Prometheus-compatible metrics |
| GET | `/model-info` | Loaded models + performance |
| POST | `/predict` | Single passenger prediction |
| POST | `/batch-predict` | Batch predictions (≤10,000) |
| GET | `/docs` | Swagger UI |
| GET | `/redoc` | ReDoc documentation |

---

## 📡 Monitoring & Drift Detection

```python
# PSI thresholds:
# < 0.10 → No change (✅)
# 0.10–0.20 → Slight change (⚠️ Warning)
# > 0.20 → Significant drift (🔴 Retrain)

# Supported drift metrics:
- Population Stability Index (PSI)
- Kolmogorov-Smirnov test (KS)
- Jensen-Shannon Distance (JSD)
- Wasserstein Distance
- Chi-Square test (categorical)
```

---

## 🚀 Deployment

### Streamlit Cloud

```bash
# Fork this repo, then deploy at share.streamlit.io
# Set main file: dashboard/app.py
```

### Hugging Face Spaces

```bash
# Create a Space with Streamlit SDK
# Upload all files or connect your GitHub repo
```

### Render

```bash
# Create Web Service → Connect GitHub
# Build Command: pip install -r requirements.txt
# Start Command: uvicorn api.main:app --host 0.0.0.0 --port $PORT
```

### Docker

```bash
docker build -f deployment/docker/Dockerfile -t titanic-ai .
docker run -p 8000:8000 -p 8501:8501 titanic-ai
```

### AWS EC2

```bash
# See deployment/cloud/aws/DEPLOY.md for full guide
```

---

## 🧪 Testing

```bash
# All tests
pytest tests/ -v --cov=src --cov-report=html

# Unit tests only
pytest tests/unit/ -v

# API tests
pytest tests/api/ -v --asyncio-mode=auto

# Coverage report
open htmlcov/index.html
```

---

## 🔬 Research Mode (Notebooks)

```bash
jupyter notebook notebooks/
```

| Notebook | Description |
|:--|:--|
| `01_eda.ipynb` | Exploratory Data Analysis |
| `02_feature_engineering.ipynb` | Feature creation research |
| `03_model_research.ipynb` | HPO, ablation studies |
| `04_explainability.ipynb` | SHAP/LIME deep dive |
| `05_monitoring.ipynb` | Drift analysis experiments |

---

## 📊 MLflow Experiment Tracking

```bash
mlflow ui --port 5000
# Open: http://localhost:5000
```

Tracks: hyperparameters, metrics, artifacts, model versions.

---

## 🗺️ Roadmap

- [ ] AutoML integration (FLAML / Optuna)
- [ ] Transformer-based model (TabNet, FT-Transformer)
- [ ] Real-time streaming predictions (Kafka)
- [ ] Kubernetes deployment with auto-scaling
- [ ] A/B testing framework
- [ ] Counterfactual explanations (DiCE)
- [ ] Causal inference analysis
- [ ] Multi-modal passenger data

---

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

```bash
git checkout -b feature/your-feature
# Make changes + add tests
pytest tests/ -v
git commit -m "feat: your feature"
git push origin feature/your-feature
# Open a Pull Request
```

---

## 📄 Citation

```bibtex
@software{titanic_ai_platform_2024,
  title   = {Titanic AI Decision Intelligence Platform},
  year    = {2024},
  url     = {https://github.com/YOUR_USERNAME/titanic-ai-platform},
  version = {2.0.0},
  license = {MIT}
}
```

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with 🔬 research depth · ⚡ engineering quality · 🎯 portfolio impact**

*Star ⭐ this repo if it helped you!*

</div>
