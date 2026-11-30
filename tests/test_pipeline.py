"""Unit and integration tests for LMS churn feature engineering, models, and playbook."""

from __future__ import annotations

from pathlib import Path

import joblib

from src.config import ChurnConfig
from src.data import generate_lms_engagement_dataset
from src.features import engineer_behavioral_features
from src.models import train_and_evaluate_models
from src.reporting import build_linkedin_carousel_pdf, write_churn_report
from src.retention import build_retention_playbook
from src.visualization import generate_all_charts


def test_feature_engineering_adds_expected_behavioral_signals() -> None:
    raw = generate_lms_engagement_dataset(n_users=150, seed=42)
    df = engineer_behavioral_features(raw)

    for col in [
        "assignment_completion_rate",
        "engagement_index",
        "inactivity_ratio",
        "support_friction_score",
        "social_learning_touches",
        "is_mobile_only",
    ]:
        assert col in df.columns
        assert df[col].isna().sum() == 0

    assert df["engagement_index"].between(0, 100).all()
    assert df["assignment_completion_rate"].between(0, 1).all()


def test_models_train_and_achieve_strong_roc_auc(tmp_path: Path) -> None:
    raw = generate_lms_engagement_dataset(n_users=500, seed=42)
    df = engineer_behavioral_features(raw)
    model_path = tmp_path / "model.joblib"

    training = train_and_evaluate_models(df, config=ChurnConfig(cv_folds=3), save_model_path=model_path)

    assert set(training.model_comparison["model"]) == {
        "Random Forest",
        "Gradient Boosting",
        "Logistic Regression",
    }
    best_row = training.model_comparison[training.model_comparison["model"] == training.best_model_name].iloc[0]
    assert best_row["test_roc_auc"] >= 0.80
    assert model_path.exists()

    saved = joblib.load(model_path)
    assert "pipeline" in saved and "threshold" in saved


def test_retention_playbook_and_outputs(tmp_path: Path) -> None:
    raw = generate_lms_engagement_dataset(n_users=300, seed=42)
    df = engineer_behavioral_features(raw)
    training = train_and_evaluate_models(df, config=ChurnConfig(cv_folds=3))
    retention = build_retention_playbook(training.scored_dataset)

    assert set(retention.risk_tier_summary["risk_tier"]) == {"Critical", "High", "Medium", "Low"}
    assert retention.overview["projected_churn_rate_pct"] < retention.overview["baseline_churn_rate_pct"]
    assert not retention.high_risk_action_list.empty

    charts = generate_all_charts(df, training, retention, tmp_path / "charts")
    assert len(charts) == 6
    assert all(p.exists() and p.stat().st_size > 10_000 for p in charts)

    report = write_churn_report(training, retention, tmp_path / "report.md")
    assert report.exists()
    assert "Internee.pk LMS User Churn Prediction" in report.read_text(encoding="utf-8")

    pdf = build_linkedin_carousel_pdf(training, retention, tmp_path / "charts", tmp_path / "carousel.pdf")
    assert pdf.exists() and pdf.stat().st_size > 50_000
