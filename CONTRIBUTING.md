# Contributing to Titanic AI Decision Intelligence Platform

Thank you for your interest in contributing! This is a research-grade open-source project and we welcome contributions of all kinds — bug fixes, new models, better XAI methods, documentation improvements, and more.

---

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Contribution Types](#contribution-types)
- [Pull Request Process](#pull-request-process)
- [Coding Standards](#coding-standards)
- [Testing Requirements](#testing-requirements)
- [Research Contributions](#research-contributions)

---

## Code of Conduct

Please read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). We enforce it.

---

## Getting Started

1. **Fork** the repository on GitHub
2. **Clone** your fork locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/titanic-ai-platform.git
   cd titanic-ai-platform
   ```
3. **Add upstream** remote:
   ```bash
   git remote add upstream https://github.com/ORIGINAL_USERNAME/titanic-ai-platform.git
   ```
4. **Create a branch** for your work:
   ```bash
   git checkout -b feature/your-feature-name
   # or
   git checkout -b fix/bug-description
   # or
   git checkout -b research/new-xai-method
   ```

---

## Development Setup

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install all dependencies (including dev tools)
pip install -r requirements.txt
pip install black flake8 isort mypy pytest-cov

# Verify setup
python run_pipeline.py --quick
pytest tests/ -v
```

---

## Contribution Types

### 🐛 Bug Fixes
- Open an issue first describing the bug
- Reference the issue in your PR: `Fixes #123`

### 🤖 New ML Models
- Add to `src/models/trainer.py` → `get_base_models()`
- Ensure the model has `predict_proba` support
- Add unit tests in `tests/unit/test_models.py`
- Document hyperparameter choices

### 🧠 XAI Methods
- Add to `src/explainability/xai_engine.py`
- Follow the existing class pattern (fit/transform/plot)
- Add to dashboard `dashboard/pages/explainability.py`

### 📊 Dashboard Pages
- New pages go in `dashboard/pages/`
- Follow the `render()` function pattern
- Use the established dark theme CSS variables

### 🔬 Research Notebooks
- Add to `notebooks/`
- Use the naming convention: `NN_topic_name.ipynb`
- Ensure cells run top-to-bottom without errors
- Include markdown explanations for all key findings

### 📚 Documentation
- Improve README, docstrings, or add guides in `docs/`
- Fix typos, clarify explanations

---

## Pull Request Process

1. **Sync with upstream** before submitting:
   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

2. **Run all checks** locally:
   ```bash
   black src/ api/ dashboard/ tests/
   flake8 src/ api/ --max-line-length=100
   isort src/ api/
   pytest tests/ -v --cov=src --cov-fail-under=80
   ```

3. **Write meaningful commits**:
   ```
   feat: add TabNet model to training pipeline
   fix: handle NaN in cabin_deck feature during inference
   docs: add AWS deployment guide
   test: add edge case for zero-fare passengers
   refactor: extract SHAP plotting to separate module
   ```

4. **Fill the PR template** completely — describe what, why, and how

5. **Link related issues**: `Closes #42`

6. **Ensure CI passes** — all GitHub Actions checks must be green

---

## Coding Standards

### Python Style
- **Black** formatting (line length 100)
- **isort** for import ordering
- **Type hints** on all public functions
- **Docstrings** on all classes and public methods (Google style)

```python
# ✅ Good
def compute_survival_probability(
    pclass: int,
    sex: str,
    age: float,
    fare: float,
) -> float:
    """
    Compute heuristic survival probability for a passenger.

    Args:
        pclass: Passenger class (1, 2, or 3).
        sex:    Passenger sex ('male' or 'female').
        age:    Age in years.
        fare:   Ticket fare in pounds.

    Returns:
        Survival probability in [0, 1].
    """
    ...

# ❌ Bad
def calc_surv(p, s, a, f):
    ...
```

### ML Code Standards
- All sklearn-compatible transformers must implement `fit` / `transform` / `fit_transform`
- Models must expose `predict_proba` for calibration and SHAP compatibility
- Hyperparameters must be documented with rationale
- Random seeds must be explicit and consistent (`random_state=42`)

### Dashboard Standards
- Use established CSS variables (`var(--accent)`, `var(--bg-card)`, etc.)
- All Plotly charts must use `paper_bgcolor="#0D1117"` and `plot_bgcolor="#161B22"`
- No hardcoded colors — use the PALETTE dict

---

## Testing Requirements

All contributions **must include tests**:

| Contribution Type | Minimum Tests Required |
|:--|:--|
| New feature/transformer | Unit tests for fit, transform, edge cases |
| New ML model | Test predict/predict_proba shape and range |
| New API endpoint | Test success case + at least 2 error cases |
| Bug fix | Regression test that fails before fix, passes after |
| Dashboard page | Smoke test (page renders without error) |

```bash
# Run tests with coverage
pytest tests/ -v --cov=src --cov-report=term-missing

# Target: 80%+ coverage on src/
```

---

## Research Contributions

For research-type contributions (new XAI methods, novel features, analysis notebooks):

1. Add a **Research Note** at the top of the file explaining the method
2. Include **citations** for non-trivial algorithms
3. Include **benchmark comparisons** vs existing methods
4. Add the notebook to `notebooks/` with full markdown explanation

```python
"""
Research Note: Counterfactual Explanations (DiCE)
==================================================
Generates the minimum perturbation to a passenger's features
that would change the predicted outcome.

Reference:
  Mothilal, R.K., Sharma, A., Tan, C. (2020).
  Explaining Machine Learning Classifiers through Diverse
  Counterfactual Explanations. FAT* 2020.
  https://arxiv.org/abs/1905.07697
"""
```

---

## Questions?

- Open a [GitHub Discussion](https://github.com/YOUR_USERNAME/titanic-ai-platform/discussions)
- For security issues, see [SECURITY.md](SECURITY.md)

Thank you for making this project better! 🚢
