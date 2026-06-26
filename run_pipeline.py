"""
Titanic AI Platform — Master Pipeline Runner
=============================================
One-command pipeline: generate data → engineer features → train 9 models → XAI → reports

Usage:
    python run_pipeline.py                     # Full pipeline
    python run_pipeline.py --steps data train  # Only data + training
    python run_pipeline.py --quick             # Fast run (small dataset)
    python run_pipeline.py --help
"""

import sys
import time
import logging
import argparse
from pathlib import Path

# ── Setup ─────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table   import Table
from rich.panel   import Panel
from rich import print as rprint

console = Console()

BANNER = """
[bold cyan]╔══════════════════════════════════════════════════════════════╗
║       🚢  TITANIC AI DECISION INTELLIGENCE PLATFORM         ║
║            Research-Grade ML Pipeline v2.0.0                ║
╚══════════════════════════════════════════════════════════════╝[/bold cyan]
"""


def step_data(n_samples: int = 100_000):
    """Step 1: Generate synthetic dataset."""
    console.rule("[bold cyan]Step 1/5 — Data Generation[/bold cyan]")

    from src.data.synthetic_generator import generate_synthetic_titanic, generate_drift_dataset

    Path("data/synthetic").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    logger.info(f"Generating {n_samples:,} synthetic passengers …")
    df = generate_synthetic_titanic(n=n_samples, seed=42)
    df.to_csv("data/synthetic/synthetic_titanic_100k.csv", index=False)
    logger.info(f"✅ Main dataset: {len(df):,} rows → data/synthetic/synthetic_titanic_100k.csv")

    drift_df = generate_drift_dataset(df, n=min(20_000, n_samples//5), drift_factor=0.4)
    drift_df.to_csv("data/synthetic/drift_titanic_20k.csv", index=False)
    logger.info(f"✅ Drift dataset: {len(drift_df):,} rows → data/synthetic/drift_titanic_20k.csv")

    return df


def step_features(df):
    """Step 2: Feature engineering."""
    console.rule("[bold cyan]Step 2/5 — Feature Engineering[/bold cyan]")
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from src.features.feature_engineering import TitanicFeatureEngineer, get_model_features

    logger.info("Fitting feature engineer …")
    fe = TitanicFeatureEngineer(
        add_family_survival=True,
        add_interaction_terms=True,
        add_polynomial_features=True,
    )
    df_eng = fe.fit_transform(df, df["Survived"])

    # Save processed
    df_eng.to_csv("data/processed/features_engineered.csv", index=False)
    logger.info(f"✅ Engineered: {df_eng.shape[0]:,} rows × {df_eng.shape[1]} features")
    logger.info(f"   New features: {df_eng.shape[1] - df.shape[1]}")

    # Feature summary
    model_features = get_model_features()
    logger.info(f"   Model features: {len(model_features)}")

    return df_eng, fe


def step_train(df_eng):
    """Step 3: Train all models."""
    console.rule("[bold cyan]Step 3/5 — Model Training[/bold cyan]")
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from src.models.trainer import TitanicModelTrainer, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, MLFLOW_AVAILABLE

    feature_cols = [
        c for c in df_eng.columns
        if c not in ["PassengerId", "Survived", "Name", "Ticket", "Cabin",
                     "_LastName", "Title", "Cabin_Deck", "Age_Group",
                     "Fare_Bin", "Wealth_Class", "Ticket_Prefix", "Class_Deck",
                     "Sex", "Embarked"]
        and df_eng[c].dtype != object
    ]

    X = df_eng[feature_cols].fillna(0)
    y = df_eng["Survived"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    logger.info(f"Train: {len(X_train):,} | Val: {len(X_val):,}")

    trainer = TitanicModelTrainer(
        experiment_name="titanic_ai_platform_v2",
        models_dir="models/trained",
        reports_dir="reports",
        use_mlflow=MLFLOW_AVAILABLE,
    )
    results = trainer.run(X_train, y_train, X_val, y_val, include_ensemble=True)
    best_name, best_model = trainer.get_best_model()

    logger.info(f"🏆 Best model: {best_name}")
    return trainer, best_name, best_model, X_train, X_val, y_val, feature_cols


def step_xai(model, X_train, X_val, y_val, feature_names):
    """Step 4: Generate XAI explanations."""
    console.rule("[bold cyan]Step 4/5 — Explainability (XAI)[/bold cyan]")
    Path("reports/figures").mkdir(parents=True, exist_ok=True)

    try:
        from src.explainability.xai_engine import generate_explanation_report
        figures = generate_explanation_report(
            model=model,
            X_train=X_train.values,
            X_val=X_val.values,
            y_val=y_val.values,
            feature_names=list(feature_names),
            model_name="BestModel",
            output_dir="reports/figures",
        )
        logger.info(f"✅ XAI report: {len(figures)} figures generated")
        for name, path in figures.items():
            if path and not path.startswith("{"):
                logger.info(f"   {name}: {path}")
    except Exception as e:
        logger.warning(f"XAI generation error (non-fatal): {e}")
        figures = {}

    return figures


def step_reports(trainer_results):
    """Step 5: Generate reports."""
    console.rule("[bold cyan]Step 5/5 — Reports[/bold cyan]")
    import json

    Path("reports/html").mkdir(parents=True, exist_ok=True)
    Path("reports/pdf").mkdir(parents=True, exist_ok=True)

    # HTML report
    html = _generate_html_report(trainer_results)
    html_path = "reports/html/model_report.html"
    with open(html_path, "w") as f:
        f.write(html)
    logger.info(f"✅ HTML report → {html_path}")

    # Summary print
    results_path = "reports/model_comparison.json"
    if Path(results_path).exists():
        with open(results_path) as f:
            metrics = json.load(f)

        table = Table(title="🏆 Model Leaderboard", style="cyan")
        table.add_column("Rank", style="yellow", width=6)
        table.add_column("Model", style="white", width=22)
        table.add_column("Accuracy", justify="right", style="green")
        table.add_column("F1", justify="right", style="green")
        table.add_column("ROC-AUC", justify="right", style="bold green")
        table.add_column("PR-AUC", justify="right")
        table.add_column("Brier", justify="right", style="red")

        sorted_models = sorted(metrics.items(), key=lambda x: x[1].get("roc_auc",0), reverse=True)
        for i, (name, m) in enumerate(sorted_models, 1):
            table.add_row(
                str(i), name,
                f"{m.get('accuracy',0):.4f}",
                f"{m.get('f1',0):.4f}",
                f"{m.get('roc_auc',0):.4f}",
                f"{m.get('pr_auc',0):.4f}",
                f"{m.get('brier',0):.4f}",
            )
        console.print(table)


def _generate_html_report(results: dict) -> str:
    rows = ""
    for name, m in sorted(results.items(), key=lambda x: x[1].get("roc_auc",0), reverse=True):
        rows += f"""
        <tr>
          <td>{name}</td>
          <td>{m.get('accuracy',0):.4f}</td>
          <td>{m.get('precision',0):.4f}</td>
          <td>{m.get('recall',0):.4f}</td>
          <td>{m.get('f1',0):.4f}</td>
          <td><b>{m.get('roc_auc',0):.4f}</b></td>
          <td>{m.get('pr_auc',0):.4f}</td>
          <td>{m.get('brier',0):.4f}</td>
          <td>{m.get('train_time_sec',0):.1f}s</td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Titanic AI Platform — Model Report</title>
  <style>
    body {{ font-family: 'Segoe UI', sans-serif; background: #0D1117; color: #E6EDF3; padding: 40px; }}
    h1 {{ color: #FFD700; }} h2 {{ color: #4FC3F7; border-bottom: 1px solid #30363D; padding-bottom: 8px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
    th {{ background: #161B22; color: #4FC3F7; padding: 12px 16px; text-align: left; }}
    td {{ padding: 10px 16px; border-bottom: 1px solid #21262D; }}
    tr:hover {{ background: #161B22; }}
    b {{ color: #FFD700; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 12px;
              background: rgba(79,195,247,0.15); color: #4FC3F7; font-size: 0.8em; }}
  </style>
</head>
<body>
  <h1>🚢 Titanic AI Platform — Model Performance Report</h1>
  <p>Generated: <span class="badge">{time.strftime('%Y-%m-%d %H:%M:%S UTC')}</span>
     Platform: <span class="badge">v2.0.0</span></p>
  <h2>Model Leaderboard</h2>
  <table>
    <thead>
      <tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th>
          <th>F1</th><th>ROC-AUC</th><th>PR-AUC</th><th>Brier</th><th>Train Time</th></tr>
    </thead>
    <tbody>{rows}</tbody>
  </table>
  <p style="color:#8B949E;font-size:0.85em;">
    Metrics computed on 20% holdout validation set. Cross-validation: 5-fold stratified.
  </p>
</body>
</html>"""


def parse_args():
    parser = argparse.ArgumentParser(description="Titanic AI Platform Pipeline Runner")
    parser.add_argument("--steps", nargs="+",
                       choices=["data","features","train","xai","reports","all"],
                       default=["all"], help="Pipeline steps to run")
    parser.add_argument("--quick", action="store_true",
                       help="Quick run with 10K samples (faster)")
    parser.add_argument("--n-samples", type=int, default=100_000,
                       help="Number of synthetic samples (default: 100000)")
    return parser.parse_args()


def main():
    args    = parse_args()
    n       = 10_000 if args.quick else args.n_samples
    steps   = args.steps
    run_all = "all" in steps

    console.print(BANNER)
    t_start = time.time()

    df = df_eng = fe = trainer = best_name = best_model = None
    X_train = X_val = y_val = feature_cols = None
    results = {}

    try:
        if run_all or "data" in steps:
            df = step_data(n_samples=n)

        if run_all or "features" in steps:
            if df is None:
                import pandas as pd
                from pathlib import Path
                csv = Path("data/synthetic/synthetic_titanic_100k.csv")
                if csv.exists():
                    df = pd.read_csv(csv)
                    logger.info(f"Loaded existing data: {len(df):,} rows")
                else:
                    df = step_data(n_samples=n)
            df_eng, fe = step_features(df)

        if run_all or "train" in steps:
            if df_eng is None:
                import pandas as pd
                df_eng = pd.read_csv("data/processed/features_engineered.csv")
            trainer, best_name, best_model, X_train, X_val, y_val, feature_cols = step_train(df_eng)
            results = trainer.results_

        if run_all or "xai" in steps:
            if best_model is not None and X_train is not None:
                step_xai(best_model, X_train, X_val, y_val, feature_cols)
            else:
                logger.warning("XAI skipped — train models first")

        if run_all or "reports" in steps:
            step_reports(results)

    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        sys.exit(1)

    elapsed = time.time() - t_start
    console.print(Panel(
        f"[bold green]✅ Pipeline complete in {elapsed:.1f}s[/bold green]\n\n"
        f"[cyan]Next steps:[/cyan]\n"
        f"  • Dashboard:  [yellow]streamlit run dashboard/app.py[/yellow]\n"
        f"  • API:        [yellow]uvicorn api.main:app --reload[/yellow]\n"
        f"  • MLflow UI:  [yellow]mlflow ui[/yellow]\n"
        f"  • Tests:      [yellow]pytest tests/ -v[/yellow]",
        title="🚢 Titanic AI Platform",
        border_style="cyan",
    ))


if __name__ == "__main__":
    main()
