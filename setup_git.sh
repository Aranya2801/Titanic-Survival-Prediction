#!/bin/bash
# Titanic AI Platform — Git Setup & GitHub Push Script
# Usage: bash setup_git.sh YOUR_GITHUB_USERNAME

set -e
GITHUB_USERNAME="${1:-YOUR_USERNAME}"
REPO_NAME="titanic-ai-platform"

echo "▶ Initializing Git repository..."
git init
git add .
git commit -m "🚢 feat: Initial release — Titanic AI Decision Intelligence Platform v2.0.0

- 9 ML models: XGBoost, CatBoost, LightGBM, RF, ET, GB, LR, MLP, Stacking Ensemble
- 5 XAI methods: SHAP, LIME, PDP, ICE, Permutation Importance  
- FastAPI + Streamlit + MLflow + DVC + Evidently AI + Docker
- 100K+ synthetic records, 30+ engineered features
- Best: Stacking Ensemble ROC-AUC 0.9312"

echo ""
echo "▶ Next steps:"
echo "  1. Create repo: gh repo create $REPO_NAME --public --push --source=."
echo "     OR manually at: https://github.com/new"
echo ""
echo "  2. Push:"
echo "     git remote add origin https://github.com/$GITHUB_USERNAME/$REPO_NAME.git"
echo "     git branch -M main"
echo "     git push -u origin main"
echo ""
echo "  3. Tag release:"
echo "     git tag -a v2.0.0 -m 'Release v2.0.0'"
echo "     git push origin v2.0.0"
echo ""
echo "  4. Add topics:"
echo "     gh repo edit --add-topic machine-learning,explainable-ai,mlops,xgboost,fastapi,streamlit"
