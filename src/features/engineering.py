"""Behavioral feature engineering from LMS activity & engagement telemetry."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES = [
    "internship_track",
    "cohort_type",
    "device_type",
]

NUMERIC_FEATURES = [
    "enrollment_tenure_days",
    "login_freq_per_week",
    "days_since_last_login",
    "login_trend_last_14d",
    "avg_session_duration_min",
    "course_completion_pct",
    "video_watch_ratio",
    "assignments_submitted",
    "assignments_missed",
    "quiz_avg_score",
    "mentor_interactions",
    "forum_posts",
    "support_tickets_opened",
    # Engineered behavioral features
    "assignment_completion_rate",
    "engagement_index",
    "inactivity_ratio",
    "support_friction_score",
    "social_learning_touches",
    "is_mobile_only",
]


def engineer_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived engagement, friction, and recency risk features."""
    out = df.copy()

    total_assignments = (out["assignments_submitted"] + out["assignments_missed"]).replace(0, np.nan)
    out["assignment_completion_rate"] = (
        (out["assignments_submitted"] / total_assignments).fillna(0.0).round(4)
    )

    # Composite engagement score (0..100) combining login cadence, completion, and video watch ratio
    norm_login = np.clip(out["login_freq_per_week"] / 7.0, 0.0, 1.0)
    norm_comp = np.clip(out["course_completion_pct"] / 100.0, 0.0, 1.0)
    norm_vid = np.clip(out["video_watch_ratio"], 0.0, 1.0)
    out["engagement_index"] = np.round((0.40 * norm_login + 0.35 * norm_comp + 0.25 * norm_vid) * 100.0, 2)

    # Fraction of tenure spent inactive since last login
    out["inactivity_ratio"] = np.round(
        out["days_since_last_login"] / np.maximum(out["enrollment_tenure_days"], 1),
        4,
    )

    # Friction index: high ticket volume combined with struggling quiz performance
    out["support_friction_score"] = np.round(
        out["support_tickets_opened"] * (1.0 + np.maximum(0.0, (70.0 - out["quiz_avg_score"]) / 50.0)),
        2,
    )

    out["social_learning_touches"] = (out["mentor_interactions"] + out["forum_posts"]).astype(int)
    out["is_mobile_only"] = (out["device_type"] == "Mobile").astype(int)

    return out


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer for tree-based or linear models."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
