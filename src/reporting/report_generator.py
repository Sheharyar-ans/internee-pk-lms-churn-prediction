"""Generate an executive Markdown report for LMS churn prediction & retention."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.models.trainer import TrainingBundle
from src.retention.playbook import RetentionBundle


def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if isinstance(val, float):
                cells.append(f"{val:,.3f}" if abs(val) < 1.0 else f"{val:,.2f}")
            elif isinstance(val, int):
                cells.append(f"{val:,}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_churn_report(
    training: TrainingBundle,
    retention: RetentionBundle,
    report_path: Path,
) -> Path:
    """Write a complete executive churn modeling and personalized retention report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    ov = retention.overview
    best_row = training.model_comparison[training.model_comparison["model"] == training.best_model_name].iloc[0]

    model_tbl = training.model_comparison[
        ["model", "cv_roc_auc_mean", "test_roc_auc", "test_pr_auc", "f1_score", "precision", "recall", "brier_score"]
    ].rename(
        columns={
            "model": "Model",
            "cv_roc_auc_mean": "5-Fold CV ROC-AUC",
            "test_roc_auc": "Test ROC-AUC",
            "test_pr_auc": "Test PR-AUC",
            "f1_score": "F1-Score",
            "precision": "Precision",
            "recall": "Recall",
            "brier_score": "Brier Score",
        }
    )

    beh_tbl = training.behavioral_summary.rename(
        columns={
            "metric": "LMS Behavioral Metric",
            "retained_avg": "Retained Avg",
            "churned_avg": "Churned Avg",
            "delta_vs_retained_pct": "Delta vs Retained (%)",
        }
    )

    fi_tbl = training.feature_importance.head(10).copy()
    fi_tbl["feature"] = fi_tbl["feature"].str.replace("_", " ").str.title()
    fi_tbl = fi_tbl.rename(
        columns={
            "feature": "Predictor Feature",
            "importance_mean": "Permutation ROC-AUC Drop",
            "importance_std": "Std Dev",
        }
    )

    tier_tbl = retention.risk_tier_summary.rename(
        columns={
            "risk_tier": "Risk Tier",
            "learners": "Learners",
            "share_of_users_pct": "Pool Share (%)",
            "avg_churn_prob_pct": "Avg Risk Prob (%)",
            "actual_churn_rate_pct": "Observed Churn (%)",
            "avg_login_per_week": "Avg Logins / Wk",
            "avg_completion_pct": "Avg Completion (%)",
        }
    )

    interv_tbl = retention.intervention_summary.rename(
        columns={
            "primary_risk_driver": "Primary Risk Driver",
            "recommended_support_action": "Personalized Support Action",
            "at_risk_learners": "At-Risk Learners",
            "avg_churn_prob_pct": "Avg Risk (%)",
            "actual_churners_captured": "Observed Churners",
        }
    )

    top_queue = retention.high_risk_action_list.head(8)[
        [
            "user_id",
            "internship_track",
            "cohort_type",
            "risk_tier",
            "churn_probability",
            "days_since_last_login",
            "assignments_missed",
            "primary_risk_driver",
        ]
    ].rename(
        columns={
            "user_id": "User ID",
            "internship_track": "Track",
            "cohort_type": "Cohort",
            "risk_tier": "Tier",
            "churn_probability": "Churn Prob",
            "days_since_last_login": "Days Inactive",
            "assignments_missed": "Missed Tasks",
            "primary_risk_driver": "Primary Driver",
        }
    )

    md = f"""# Internee.pk LMS User Churn Prediction & Personalized Retention Report

> **Generated:** {generated_at} | **Selected Model:** `{training.best_model_name}` | **Learners Analyzed:** `{ov['total_learners']:,}`

---

## 1. Executive Summary

| KPI | Value |
| --- | --- |
| Total LMS Learners Analyzed | **{ov['total_learners']:,}** |
| Baseline Platform Churn Rate | **{ov['baseline_churn_rate_pct']:.2f}%** ({ov['baseline_churners']:,} learners) |
| Winning Classifier | **{training.best_model_name}** (Threshold = `{training.optimal_threshold:.2f}`) |
| Holdout Test ROC-AUC / PR-AUC | **{best_row['test_roc_auc']:.3f} / {best_row['test_pr_auc']:.3f}** |
| Holdout F1-Score / Recall / Precision | **{best_row['f1_score']:.3f} / {best_row['recall']:.3f} / {best_row['precision']:.3f}** |
| Critical + High-Risk Learners Flagged | **{ov['critical_learners'] + ov['high_risk_learners']:,}** ({ov['critical_learners']} Critical, {ov['high_risk_learners']} High) |
| Projected Churn Rate After Personalized Support | **{ov['projected_churn_rate_pct']:.2f}%** (~**{ov['expected_learners_saved']}** learners saved, **-{ov['relative_churn_reduction_pct']:.1f}%** relative churn) |

---

## 2. Behavioral Analysis: Churned vs. Retained Learners

{_df_to_markdown(beh_tbl)}

![Behavioral Churn Drivers](../charts/01_behavioral_churn_drivers.png)

---

## 3. Model Comparison (Random Forest vs. Gradient Boosting vs. Baseline)

{_df_to_markdown(model_tbl)}

![ROC and PR Curves](../charts/02_model_performance_roc_pr.png)

![Confusion Matrix and Metrics](../charts/03_confusion_matrix_and_metrics.png)

---

## 4. Top Churn Predictors (Permutation Feature Importance)

{_df_to_markdown(fi_tbl)}

![Feature Importance Drivers](../charts/04_feature_importance_drivers.png)

---

## 5. Learner Risk Tiering & Cohort Vulnerability

{_df_to_markdown(tier_tbl)}

![Risk Tier Segmentation](../charts/05_risk_tier_segmentation.png)

---

## 6. Personalized Support Playbook & Expected Retention Lift

{_df_to_markdown(interv_tbl)}

![Personalized Retention Impact](../charts/06_personalized_retention_impact.png)

---

## 7. Priority Intervention Queue (Top 8 Highest-Risk Learners)

{_df_to_markdown(top_queue)}
"""

    report_path.write_text(md, encoding="utf-8")
    return report_path
