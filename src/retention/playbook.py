"""Assign churn risk tiers, personal risk drivers, and tailored LMS support actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import ChurnConfig


@dataclass
class RetentionBundle:
    """Outputs of the personalized retention segmentation and ROI simulator."""

    overview: dict[str, Any]
    enriched_learners: pd.DataFrame
    risk_tier_summary: pd.DataFrame
    intervention_summary: pd.DataFrame
    track_cohort_churn: pd.DataFrame
    high_risk_action_list: pd.DataFrame


def _assign_risk_tier(prob: float, cfg: ChurnConfig) -> str:
    if prob >= cfg.critical_risk_threshold:
        return "Critical"
    if prob >= cfg.high_risk_threshold:
        return "High"
    if prob >= cfg.medium_risk_threshold:
        return "Medium"
    return "Low"


def _diagnose_primary_driver_and_action(row: pd.Series) -> tuple[str, str]:
    """Rank behavioral risk signals by severity and pick the most actionable trigger."""
    if float(row.get("churn_probability", 0.0)) < 0.35:
        return (
            "Healthy / Steady Engagement",
            "Maintain automated milestone recognition & badge progression",
        )

    candidates: list[tuple[float, str, str]] = [
        (
            max(0.0, (float(row["days_since_last_login"]) - 11.0) / 14.0),
            "Extended Inactivity (14+ Days)",
            "Trigger 1-on-1 mentor WhatsApp/call check-in + send 15-min quick-win re-entry task",
        ),
        (
            max(0.0, (float(row["assignments_missed"]) - 1.5) / 3.2 + (0.65 - float(row["assignment_completion_rate"])) * 1.4),
            "Missed Assignment Backlog",
            "Offer 48-hour micro-deadline extension + starter boilerplate & peer buddy pairing",
        ),
        (
            max(0.0, (float(row["support_tickets_opened"]) - 1.2) / 2.6),
            "Unresolved Support Friction",
            "Escalate open LMS tickets to priority technical support within 12 hours",
        ),
        (
            max(0.0, (66.0 - float(row["quiz_avg_score"])) / 22.0),
            "Low Concept / Quiz Mastery",
            "Unlock remedial recap playlist + invite to weekly live doubt-clearing clinic",
        ),
        (
            max(0.0, (-12.0 - float(row["login_trend_last_14d"])) / 38.0),
            "Drop in 14-Day Login Momentum",
            "Send personalized progress milestone nudge + weekly study schedule reminder",
        ),
        (
            1.05 if (row["cohort_type"] == "Self-Paced" and int(row["mentor_interactions"]) <= 1) else 0.0,
            "Isolated Self-Paced Learner",
            "Auto-enroll into peer Discord/Slack accountability pod + mentor office hours",
        ),
    ]
    best = max(candidates, key=lambda item: item[0])
    if best[0] <= 0.0:
        return (
            "General Engagement Slowdown",
            "Send tailored mentor check-in message with upcoming milestone checklist",
        )
    return best[1], best[2]


def build_retention_playbook(
    scored_df: pd.DataFrame,
    config: ChurnConfig | None = None,
) -> RetentionBundle:
    """Segment learners by risk tier and simulate personalized support churn reduction."""
    cfg = config or ChurnConfig()
    df = scored_df.copy()

    df["risk_tier"] = df["churn_probability"].apply(lambda p: _assign_risk_tier(float(p), cfg))
    drivers_actions = df.apply(_diagnose_primary_driver_and_action, axis=1)
    df["primary_risk_driver"] = [d[0] for d in drivers_actions]
    df["recommended_support_action"] = [d[1] for d in drivers_actions]

    tier_order = ["Critical", "High", "Medium", "Low"]
    tier_rows: list[dict[str, Any]] = []
    for tier in tier_order:
        sub = df[df["risk_tier"] == tier]
        tier_rows.append(
            {
                "risk_tier": tier,
                "learners": int(len(sub)),
                "share_of_users_pct": round(len(sub) / max(len(df), 1) * 100.0, 1),
                "avg_churn_prob_pct": round(float(sub["churn_probability"].mean()) * 100.0, 1) if not sub.empty else 0.0,
                "actual_churn_rate_pct": round(float(sub["churned"].mean()) * 100.0, 1) if not sub.empty else 0.0,
                "avg_login_per_week": round(float(sub["login_freq_per_week"].mean()), 2) if not sub.empty else 0.0,
                "avg_completion_pct": round(float(sub["course_completion_pct"].mean()), 1) if not sub.empty else 0.0,
            }
        )
    risk_tier_summary = pd.DataFrame(tier_rows)

    # Intervention distribution across at-risk learners (Critical + High + Medium)
    at_risk = df[df["risk_tier"].isin(["Critical", "High", "Medium"])].copy()
    intervention_summary = (
        at_risk.groupby(["primary_risk_driver", "recommended_support_action"], as_index=False)
        .agg(
            at_risk_learners=("user_id", "count"),
            avg_churn_prob_pct=("churn_probability", lambda s: round(float(s.mean()) * 100.0, 1)),
            actual_churners_captured=("churned", "sum"),
        )
        .sort_values("at_risk_learners", ascending=False)
        .reset_index(drop=True)
    )

    # Track x Cohort churn heatmap breakdown
    track_cohort_churn = (
        df.groupby(["internship_track", "cohort_type"], as_index=False)
        .agg(
            learners=("user_id", "count"),
            churn_rate_pct=("churned", lambda s: round(float(s.mean()) * 100.0, 1)),
            avg_engagement_index=("engagement_index", lambda s: round(float(s.mean()), 1)),
        )
        .sort_values("churn_rate_pct", ascending=False)
        .reset_index(drop=True)
    )

    # Projected churn reduction from targeted personalized support
    total_users = len(df)
    baseline_churners = int(df["churned"].sum())
    baseline_churn_rate = baseline_churners / max(total_users, 1) * 100.0

    # Expected saves on true/predicted churners in each intervened tier (conservative)
    crit_expected_churners = float(df.loc[df["risk_tier"] == "Critical", "churn_probability"].sum())
    high_expected_churners = float(df.loc[df["risk_tier"] == "High", "churn_probability"].sum())
    med_expected_churners = float(df.loc[df["risk_tier"] == "Medium", "churn_probability"].sum())

    expected_saved = (
        crit_expected_churners * cfg.critical_save_rate
        + high_expected_churners * cfg.high_save_rate
        + med_expected_churners * cfg.medium_save_rate
    )
    projected_churners = max(baseline_churners - expected_saved, 0.0)
    projected_churn_rate = projected_churners / max(total_users, 1) * 100.0
    relative_churn_reduction_pct = (
        (baseline_churn_rate - projected_churn_rate) / baseline_churn_rate * 100.0
        if baseline_churn_rate > 0
        else 0.0
    )

    # Top priority intervention queue (sorted by highest churn probability)
    action_cols = [
        "user_id",
        "internship_track",
        "cohort_type",
        "risk_tier",
        "churn_probability",
        "days_since_last_login",
        "login_freq_per_week",
        "course_completion_pct",
        "assignments_missed",
        "primary_risk_driver",
        "recommended_support_action",
    ]
    high_risk_action_list = (
        df[df["risk_tier"].isin(["Critical", "High"])]
        .sort_values("churn_probability", ascending=False)[action_cols]
        .reset_index(drop=True)
    )

    overview = {
        "total_learners": total_users,
        "baseline_churners": baseline_churners,
        "baseline_churn_rate_pct": round(baseline_churn_rate, 2),
        "critical_learners": int((df["risk_tier"] == "Critical").sum()),
        "high_risk_learners": int((df["risk_tier"] == "High").sum()),
        "medium_risk_learners": int((df["risk_tier"] == "Medium").sum()),
        "low_risk_learners": int((df["risk_tier"] == "Low").sum()),
        "expected_learners_saved": int(round(expected_saved)),
        "projected_churn_rate_pct": round(projected_churn_rate, 2),
        "relative_churn_reduction_pct": round(relative_churn_reduction_pct, 1),
    }

    return RetentionBundle(
        overview=overview,
        enriched_learners=df,
        risk_tier_summary=risk_tier_summary,
        intervention_summary=intervention_summary,
        track_cohort_churn=track_cohort_churn,
        high_risk_action_list=high_risk_action_list,
    )
