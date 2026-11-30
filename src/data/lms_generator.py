"""Realistic Internee.pk LMS engagement logs & user activity dataset generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TRACKS = [
    "Data Science & Analytics",
    "Full-Stack Web (MERN)",
    "AI & Machine Learning",
    "Backend Python",
    "Flutter Mobile",
    "UI/UX Design",
]

COHORT_TYPES = ["Mentor-Led", "Self-Paced", "University-Partner"]
DEVICE_TYPES = ["Desktop", "Mobile", "Both"]


def generate_lms_engagement_dataset(n_users: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate realistic LMS activity telemetry with non-linear behavioral churn dynamics.

    Captures login frequency, recency (days since last login), login momentum drop,
    course completion, video watch ratio, assignments submitted vs missed, quiz scores,
    mentor interactions, forum participation, and unresolved support friction.
    """
    rng = np.random.default_rng(seed)

    user_ids = [f"LMS-{i:04d}" for i in range(1, n_users + 1)]
    tracks = rng.choice(TRACKS, size=n_users, p=[0.22, 0.22, 0.16, 0.14, 0.13, 0.13])
    cohorts = rng.choice(COHORT_TYPES, size=n_users, p=[0.42, 0.36, 0.22])
    devices = rng.choice(DEVICE_TYPES, size=n_users, p=[0.46, 0.26, 0.28])

    # Latent learner motivation factor (0..1) drives correlated realistic behavior
    motivation = rng.beta(a=2.3, b=1.7, size=n_users)

    # Cohort & device subtle structural effects
    cohort_boost = np.where(cohorts == "Mentor-Led", 0.10, np.where(cohorts == "University-Partner", 0.04, -0.09))
    device_boost = np.where(devices == "Both", 0.06, np.where(devices == "Desktop", 0.02, -0.07))
    eff_engagement = np.clip(motivation + cohort_boost + device_boost + rng.normal(0, 0.08, n_users), 0.03, 0.98)

    tenure_days = rng.integers(14, 120, size=n_users)
    login_freq_per_week = np.round(np.clip(eff_engagement * 6.8 + rng.normal(0, 0.9, n_users), 0.2, 8.5), 2)
    avg_session_duration_min = np.round(np.clip(12 + eff_engagement * 52 + rng.normal(0, 8.5, n_users), 5.0, 95.0), 1)

    # Days since last login rises sharply for disengaged learners
    days_since_last_login = np.clip(
        np.round((1.0 - eff_engagement) * 26 + rng.exponential(scale=3.2, size=n_users)),
        0,
        45,
    ).astype(int)

    # Login momentum over last 14 days (% change vs prior 14 days)
    login_trend_last_14d = np.round(
        np.clip((eff_engagement - 0.48) * 95 + rng.normal(0, 18.0, n_users), -85.0, 75.0),
        1,
    )

    # Course progress & video watch ratio
    course_completion_pct = np.round(
        np.clip(eff_engagement * 88 + (tenure_days / 120.0) * 14 + rng.normal(0, 10.0, n_users), 3.0, 100.0),
        1,
    )
    video_watch_ratio = np.round(
        np.clip(eff_engagement * 0.92 + rng.normal(0, 0.10, n_users), 0.08, 1.0),
        3,
    )

    # Assignments submitted vs missed
    total_due = np.clip(np.round(tenure_days / 11.0).astype(int), 2, 10)
    submit_prob = np.clip(eff_engagement * 0.96 + rng.normal(0, 0.08, n_users), 0.08, 0.99)
    assignments_submitted = rng.binomial(n=total_due, p=submit_prob)
    assignments_missed = total_due - assignments_submitted

    quiz_avg_score = np.round(
        np.clip(38 + eff_engagement * 56 + rng.normal(0, 8.5, n_users), 22.0, 100.0),
        1,
    )

    mentor_interactions = np.clip(
        rng.poisson(lam=np.maximum(0.25, eff_engagement * 4.5 + np.where(cohorts == "Mentor-Led", 1.8, 0.0))),
        0,
        18,
    )
    forum_posts = np.clip(rng.poisson(lam=np.maximum(0.15, eff_engagement * 3.2)), 0, 16)

    # Support friction: disengaged or struggling users open more unresolved tickets
    ticket_lam = np.where(quiz_avg_score < 60, 2.2, 0.7) + np.where(devices == "Mobile", 0.5, 0.0)
    support_tickets_opened = np.clip(rng.poisson(lam=ticket_lam), 0, 8)

    # Non-linear churn log-odds combining behavioral signals + interaction terms
    z = (
        -1.35
        - 0.58 * (login_freq_per_week - 3.2)
        + 0.145 * (days_since_last_login - 9.0)
        - 0.032 * (course_completion_pct - 50.0)
        + 0.42 * assignments_missed
        - 0.025 * (login_trend_last_14d)
        - 0.028 * (quiz_avg_score - 65.0)
        - 0.24 * mentor_interactions
        + 0.34 * np.maximum(0, support_tickets_opened - 1)
        + 0.55 * ((days_since_last_login >= 14) & (assignments_missed >= 2)).astype(float)
        + 0.42 * ((cohorts == "Self-Paced") & (mentor_interactions == 0)).astype(float)
        + 0.30 * (devices == "Mobile").astype(float)
        + rng.normal(0, 0.65, n_users)  # Realistic irreducible human noise
    )
    churn_prob_true = 1.0 / (1.0 + np.exp(-z))
    churned = (rng.random(n_users) < churn_prob_true).astype(int)

    return pd.DataFrame(
        {
            "user_id": user_ids,
            "internship_track": tracks,
            "cohort_type": cohorts,
            "device_type": devices,
            "enrollment_tenure_days": tenure_days,
            "login_freq_per_week": login_freq_per_week,
            "days_since_last_login": days_since_last_login,
            "login_trend_last_14d": login_trend_last_14d,
            "avg_session_duration_min": avg_session_duration_min,
            "course_completion_pct": course_completion_pct,
            "video_watch_ratio": video_watch_ratio,
            "assignments_submitted": assignments_submitted,
            "assignments_missed": assignments_missed,
            "quiz_avg_score": quiz_avg_score,
            "mentor_interactions": mentor_interactions,
            "forum_posts": forum_posts,
            "support_tickets_opened": support_tickets_opened,
            "churned": churned,
        }
    )


def load_lms_dataset(path: Path) -> pd.DataFrame:
    """Load an external CSV dataset of LMS engagement logs."""
    if not path.exists():
        raise FileNotFoundError(f"LMS dataset not found: {path}")
    return pd.read_csv(path)
