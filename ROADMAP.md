# Roadmap

## v2.1.0 — Model Intelligence (Q2 2024)

- [ ] **AutoML**: FLAML / Optuna hyperparameter optimization with Bayesian search
- [ ] **TabNet**: Attention-based tabular deep learning model
- [ ] **FT-Transformer**: Feature tokenizer transformer for tabular data
- [ ] **Calibration**: Platt scaling, isotonic regression for probability calibration
- [ ] **Threshold optimization**: Precision-recall tradeoff interactive tool
- [ ] **Learning curves**: Sample efficiency analysis per model

## v2.2.0 — Advanced XAI (Q3 2024)

- [ ] **DiCE**: Diverse counterfactual explanations ("What if Age=10?")
- [ ] **SHAP interactions**: Feature interaction SHAP values heatmap
- [ ] **Anchors**: Rule-based local explanations
- [ ] **ALE plots**: Accumulated Local Effects (handles correlated features)
- [ ] **Global surrogate**: Decision tree trained on model predictions
- [ ] **Explanation comparison**: Side-by-side SHAP vs LIME vs Permutation

## v2.3.0 — MLOps Maturity (Q4 2024)

- [ ] **Kubernetes**: Helm chart with auto-scaling HPA
- [ ] **Model A/B testing**: Traffic splitting between model versions
- [ ] **Feature store**: Feast integration for online/offline feature serving
- [ ] **Data quality gates**: Great Expectations validation in pipeline
- [ ] **Model cards**: Automated fairness and bias analysis
- [ ] **Shadow mode**: New model runs alongside production without serving

## v3.0.0 — Research Platform (2025)

- [ ] **Causal inference**: DoWhy integration for causal survival analysis
- [ ] **Multi-task learning**: Jointly predict survival + age + class from demographics
- [ ] **Streaming predictions**: Apache Kafka + Faust real-time pipeline
- [ ] **Graph neural networks**: Passenger social network survival modeling
- [ ] **Federated learning**: Privacy-preserving multi-dataset training
- [ ] **Synthetic data quality**: Fidelity metrics, FID scores for tabular data

## Infrastructure

- [ ] Terraform IaC for AWS/GCP/Azure
- [ ] GitHub Container Registry (GHCR) auto-publishing
- [ ] Grafana + Prometheus observability stack
- [ ] OpenTelemetry distributed tracing
- [ ] Multi-region deployment guide

## Research Directions

- [ ] Historical accuracy validation against ship manifests
- [ ] Fairness analysis: Does the model reflect historical bias?
- [ ] Synthetic data as privacy-preserving alternative to real data
- [ ] Cross-dataset transfer learning (other maritime disasters)
- [ ] Uncertainty quantification: Conformal prediction intervals
