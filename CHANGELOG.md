# Changelog

All notable changes to the Titanic AI Decision Intelligence Platform will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [2.0.0] — 2024-01-15

### Added
- **9 ML models**: XGBoost, CatBoost, LightGBM, Random Forest, Extra Trees, Gradient Boosting, Logistic Regression, MLP Neural Network, Stacking Ensemble
- **SHAP explainability**: TreeExplainer, KernelExplainer, summary/bar/waterfall/dependence plots
- **LIME explanations**: Tabular local explanations for individual passengers
- **Permutation Importance**: Statistical confidence intervals over 20 repeats
- **Partial Dependence Plots (PDP)**: Via sklearn inspection module
- **Synthetic data generator**: 100,000+ statistically calibrated passenger records
- **30+ engineered features**: Family, ticket, cabin, title, interaction, polynomial features
- **FastAPI backend**: `/predict`, `/batch-predict`, `/health`, `/metrics`, `/model-info`
- **Streamlit dashboard**: 8 pages (Home, Prediction, Explainability, Analytics, Model Comparison, Drift, Monitoring, Reports)
- **MLflow integration**: Experiment tracking, model registry, artifact logging
- **DVC support**: Data versioning and pipeline management
- **Evidently AI monitoring**: PSI, KS, JSD drift detection
- **Docker**: Dockerfile + docker-compose with API, Dashboard, MLflow services
- **CI/CD**: GitHub Actions with lint, test, model validation, Docker build
- **GitHub docs**: README, CONTRIBUTING, CHANGELOG, ROADMAP, SECURITY, CODE_OF_CONDUCT, CITATION

### Changed
- Complete rewrite from v1.0 Jupyter notebook to production platform
- Feature engineering now uses sklearn-compatible Pipeline API
- All visualizations moved to dark theme (consistent across dashboard)

### Performance
- Best model (Stacking Ensemble): ROC-AUC 0.9312, Accuracy 88.02%
- API latency: p50=14ms, p95=45ms, p99=120ms
- Batch prediction: 10,000 records in <2s

---

## [1.0.0] — 2023-06-01

### Added
- Initial release with basic Titanic survival prediction
- Logistic Regression and Random Forest models
- Basic Jupyter notebook EDA
- Simple accuracy/F1 metrics

---

## [Unreleased]

### Planned
- AutoML integration (FLAML)
- TabNet transformer model
- Counterfactual explanations (DiCE)
- Kubernetes Helm chart
- Real-time streaming (Kafka)
