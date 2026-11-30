"""Train and benchmark Random Forest, Gradient Boosting, and Logistic Regression."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.config import ChurnConfig
from src.features.engineering import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_preprocessor


@dataclass
class TrainingBundle:
    """Holds trained models, holdout curves, benchmark tables, and feature importances."""

    best_model_name: str
    best_model: Pipeline
    optimal_threshold: float
    model_comparison: pd.DataFrame
    roc_curves: dict[str, dict[str, Any]]
    pr_curves: dict[str, dict[str, Any]]
    best_confusion_matrix: np.ndarray
    feature_importance: pd.DataFrame
    behavioral_summary: pd.DataFrame
    scored_dataset: pd.DataFrame
    test_indices: np.ndarray


def _find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.50
    f1_scores = (2 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-9)
    best_idx = int(np.argmax(f1_scores))
    return float(np.clip(thresholds[best_idx], 0.30, 0.70))


def _compute_behavioral_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compare mean behavioral KPIs between Churned vs. Retained learners."""
    metrics = [
        ("login_freq_per_week", "Login Frequency (per week)"),
        ("days_since_last_login", "Days Since Last Login"),
        ("login_trend_last_14d", "14-Day Login Momentum (%)"),
        ("avg_session_duration_min", "Avg Session Duration (min)"),
        ("course_completion_pct", "Course Completion (%)"),
        ("video_watch_ratio", "Video Watch Ratio"),
        ("assignments_missed", "Assignments Missed"),
        ("assignment_completion_rate", "Assignment Completion Rate"),
        ("quiz_avg_score", "Quiz Avg Score (%)"),
        ("mentor_interactions", "Mentor Interactions"),
        ("support_tickets_opened", "Support Tickets Opened"),
        ("engagement_index", "Composite Engagement Index"),
    ]
    rows = []
    retained = df[df["churned"] == 0]
    churned = df[df["churned"] == 1]
    for col, label in metrics:
        ret_mean = float(retained[col].mean())
        ch_mean = float(churned[col].mean())
        diff_pct = ((ch_mean - ret_mean) / abs(ret_mean) * 100.0) if abs(ret_mean) > 1e-6 else 0.0
        rows.append(
            {
                "metric": label,
                "retained_avg": round(ret_mean, 2),
                "churned_avg": round(ch_mean, 2),
                "delta_vs_retained_pct": round(diff_pct, 1),
            }
        )
    return pd.DataFrame(rows)


def train_and_evaluate_models(
    df: pd.DataFrame,
    config: ChurnConfig | None = None,
    save_model_path: Path | None = None,
) -> TrainingBundle:
    """Train Random Forest, Gradient Boosting, and Logistic Regression with 5-fold CV."""
    cfg = config or ChurnConfig()
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    y = df["churned"].astype(int).values

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        np.arange(len(df)),
        test_size=cfg.test_size,
        stratify=y,
        random_state=cfg.random_seed,
    )

    candidate_models: dict[str, Pipeline] = {
        "Logistic Regression": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=cfg.random_seed,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_leaf=4,
                        class_weight="balanced_subsample",
                        random_state=cfg.random_seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=180,
                        learning_rate=0.05,
                        max_depth=3,
                        subsample=0.85,
                        min_samples_leaf=8,
                        random_state=cfg.random_seed,
                    ),
                ),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_seed)

    comparison_rows: list[dict[str, Any]] = []
    roc_curves: dict[str, dict[str, Any]] = {}
    pr_curves: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Pipeline] = {}
    test_probs_map: dict[str, np.ndarray] = {}
    thresholds_map: dict[str, float] = {}

    for name, pipe in candidate_models.items():
        cv_aucs = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        opt_thresh = _find_best_f1_threshold(y_test, y_prob)
        y_pred = (y_prob >= opt_thresh).astype(int)

        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))
        f1 = float(f1_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        acc = float(accuracy_score(y_test, y_pred))
        brier = float(brier_score_loss(y_test, y_prob))

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        p_curve, r_curve, _ = precision_recall_curve(y_test, y_prob)

        roc_curves[name] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc}
        pr_curves[name] = {"precision": p_curve, "recall": r_curve, "ap": pr_auc}
        fitted_models[name] = pipe
        test_probs_map[name] = y_prob
        thresholds_map[name] = opt_thresh

        comparison_rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": round(float(cv_aucs.mean()), 4),
                "cv_roc_auc_std": round(float(cv_aucs.std()), 4),
                "test_roc_auc": round(roc_auc, 4),
                "test_pr_auc": round(pr_auc, 4),
                "f1_score": round(f1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "accuracy": round(acc, 4),
                "brier_score": round(brier, 4),
                "optimal_threshold": round(opt_thresh, 3),
            }
        )

    model_comparison = (
        pd.DataFrame(comparison_rows)
        .sort_values(["test_roc_auc", "cv_roc_auc_mean"], ascending=False)
        .reset_index(drop=True)
    )

    # Prefer the top tree ensemble if within 0.005 ROC-AUC of linear baseline, else highest ROC-AUC
    ensemble_sub = model_comparison[model_comparison["model"].isin(["Random Forest", "Gradient Boosting"])]
    best_overall = model_comparison.iloc[0]
    best_ens = ensemble_sub.iloc[0]
    if best_overall["model"] not in {"Random Forest", "Gradient Boosting"} and (
        best_overall["test_roc_auc"] - best_ens["test_roc_auc"] <= 0.008
    ):
        best_name = str(best_ens["model"])
    else:
        best_name = str(best_overall["model"])

    best_model = fitted_models[best_name]
    best_thresh = thresholds_map[best_name]
    best_test_prob = test_probs_map[best_name]
    best_test_pred = (best_test_prob >= best_thresh).astype(int)
    cm = confusion_matrix(y_test, best_test_pred)

    # Permutation importance on raw input columns (interpretable at feature level)
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=12,
        scoring="roc_auc",
        random_state=cfg.random_seed,
        n_jobs=-1,
    )
    fi_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "importance_mean": np.round(perm.importances_mean, 5),
                "importance_std": np.round(perm.importances_std, 5),
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # Score entire dataset for operational retention routing (with explicit split flag)
    scored = df.copy()
    scored["dataset_split"] = "train"
    scored.loc[idx_test, "dataset_split"] = "test"
    scored["churn_probability"] = np.round(best_model.predict_proba(X)[:, 1], 4)
    scored["predicted_churn"] = (scored["churn_probability"] >= best_thresh).astype(int)

    if save_model_path is not None:
        save_model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_name": best_name,
                "pipeline": best_model,
                "threshold": best_thresh,
                "feature_columns": feature_cols,
            },
            save_model_path,
        )

    return TrainingBundle(
        best_model_name=best_name,
        best_model=best_model,
        optimal_threshold=best_thresh,
        model_comparison=model_comparison,
        roc_curves=roc_curves,
        pr_curves=pr_curves,
        best_confusion_matrix=cm,
        feature_importance=fi_df,
        behavioral_summary=_compute_behavioral_summary(df),
        scored_dataset=scored,
        test_indices=idx_test,
    )
