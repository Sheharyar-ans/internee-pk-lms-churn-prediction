"""Generate 6 crisp 300-DPI charts covering behavior, models, drivers, and retention impact."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.models.trainer import TrainingBundle
from src.retention.playbook import RetentionBundle

STATUS_COLORS = {"Retained": "#16A34A", "Churned": "#DC2626"}
MODEL_COLORS = {
    "Gradient Boosting": "#16A34A",
    "Random Forest": "#0A66C2",
    "Logistic Regression": "#6D28D9",
}
TIER_COLORS = {
    "Critical": "#DC2626",
    "High": "#F59E0B",
    "Medium": "#0A66C2",
    "Low": "#16A34A",
}


def _configure_theme() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#D9DFE6",
            "axes.titleweight": "bold",
            "axes.titlesize": 12.2,
            "axes.labelsize": 10.2,
            "grid.color": "#E6EAEF",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
        }
    )


def _chart_behavioral_drivers(df: pd.DataFrame, out_dir: Path) -> Path:
    plot_df = df.copy()
    plot_df["Status"] = np.where(plot_df["churned"] == 1, "Churned", "Retained")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    panels = [
        ("login_freq_per_week", "Weekly Login Frequency (Logins / Week)"),
        ("days_since_last_login", "Inactivity Gap (Days Since Last Login)"),
        ("course_completion_pct", "Course Completion Progress (%)"),
        ("assignments_missed", "Missed Assignments Count"),
    ]
    for ax, (col, title) in zip(axes.flat, panels):
        sns.kdeplot(
            data=plot_df,
            x=col,
            hue="Status",
            palette=STATUS_COLORS,
            fill=True,
            alpha=0.32,
            linewidth=2.2,
            common_norm=False,
            ax=ax,
        )
        ret_med = plot_df.loc[plot_df["Status"] == "Retained", col].median()
        ch_med = plot_df.loc[plot_df["Status"] == "Churned", col].median()
        ax.axvline(ret_med, color="#15803D", linestyle="--", lw=1.4)
        ax.axvline(ch_med, color="#B91C1C", linestyle="--", lw=1.4)
        ax.set_title(f"{title}\n(Medians: Retained {ret_med:.1f} vs. Churned {ch_med:.1f})", fontsize=11.0)
        ax.set_ylabel("Density")

    fig.suptitle("LMS User Behavior Profile — Churned vs. Retained Learners", fontsize=14.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = out_dir / "01_behavioral_churn_drivers.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_roc_pr_curves(training: TrainingBundle, out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5))

    for name, data in training.roc_curves.items():
        col = MODEL_COLORS.get(name, "#0F172A")
        lw = 2.8 if name == training.best_model_name else 2.0
        ax1.plot(data["fpr"], data["tpr"], label=f"{name} (AUC = {data['auc']:.3f})", color=col, lw=lw)

    ax1.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", lw=1.2, label="Random Guess (0.500)")
    ax1.set_title("Holdout Test ROC Curves")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.legend(frameon=True, facecolor="white", loc="lower right", fontsize=9.2)

    for name, data in training.pr_curves.items():
        col = MODEL_COLORS.get(name, "#0F172A")
        lw = 2.8 if name == training.best_model_name else 2.0
        ax2.plot(data["recall"], data["precision"], label=f"{name} (AP = {data['ap']:.3f})", color=col, lw=lw)

    ax2.set_title("Holdout Test Precision-Recall Curves")
    ax2.set_xlabel("Recall (Churned Learners Caught)")
    ax2.set_ylabel("Precision")
    ax2.legend(frameon=True, facecolor="white", loc="lower left", fontsize=9.2)

    fig.suptitle(f"Model Discrimination Benchmark — Winner: {training.best_model_name}", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = out_dir / "02_model_performance_roc_pr.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_confusion_and_metrics(training: TrainingBundle, out_dir: Path) -> Path:
    comp = training.model_comparison.copy()
    cm = training.best_confusion_matrix

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Confusion Matrix Heatmap
    cm_pct = cm / cm.sum() * 100.0
    annot = np.array([[f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        linewidths=1.5,
        xticklabels=["Predicted Retained", "Predicted Churned"],
        yticklabels=["Actual Retained", "Actual Churned"],
        annot_kws={"size": 11.5, "weight": "bold"},
        ax=ax1,
    )
    ax1.set_title(f"{training.best_model_name} Confusion Matrix (Threshold = {training.optimal_threshold:.2f})")

    # Panel B: Multi-metric comparison bar chart
    x = np.arange(len(comp))
    w = 0.2
    m_cols = [
        ("test_roc_auc", "ROC-AUC", "#0A66C2"),
        ("test_pr_auc", "PR-AUC", "#6D28D9"),
        ("f1_score", "F1-Score", "#16A34A"),
        ("recall", "Recall", "#F59E0B"),
    ]
    for offset, (col, label, color) in enumerate(m_cols):
        bars = ax2.bar(x + (offset - 1.5) * w, comp[col] * 100.0, width=w, label=label, color=color)
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(comp["model"], fontsize=9.5)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Holdout Test Metrics Across Candidate Models")
    ax2.legend(frameon=True, facecolor="white", loc="lower right", ncol=2, fontsize=8.8)

    fig.suptitle("Classification Accuracy & Error Analysis on Holdout Set (n = 240)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = out_dir / "03_confusion_matrix_and_metrics.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_feature_importance(training: TrainingBundle, out_dir: Path) -> Path:
    top_fi = training.feature_importance.head(12).copy()
    top_fi = top_fi.sort_values("importance_mean", ascending=True)
    clean_names = [f.replace("_", " ").title() for f in top_fi["feature"]]

    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    y = np.arange(len(top_fi))
    colors = ["#0A66C2" if i < len(top_fi) - 4 else "#16A34A" for i in range(len(top_fi))]

    ax.barh(y, top_fi["importance_mean"], xerr=top_fi["importance_std"], color=colors, height=0.64, ecolor="#475569", capsize=3)
    for idx, val in enumerate(top_fi["importance_mean"]):
        ax.text(val + top_fi["importance_std"].iloc[idx] + 0.0012, idx, f"{val:.4f}", va="center", ha="left", fontsize=8.8, fontweight="semibold", color="#0F172A")

    ax.set_yticks(y)
    ax.set_yticklabels(clean_names, fontsize=9.6)
    ax.set_xlim(0, (top_fi["importance_mean"] + top_fi["importance_std"]).max() * 1.22)
    ax.set_xlabel("Permutation Importance (ROC-AUC Drop When Feature Is Shuffled)")
    ax.set_title(f"Top 12 Behavioral Churn Predictors — {training.best_model_name}")

    plt.tight_layout()
    path = out_dir / "04_feature_importance_drivers.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_risk_tier_segmentation(retention: RetentionBundle, out_dir: Path) -> Path:
    tiers = retention.risk_tier_summary.copy()
    pivot = retention.track_cohort_churn.pivot(index="internship_track", columns="cohort_type", values="churn_rate_pct")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: Risk Tier Distribution & Actual Churn Rate
    x = np.arange(len(tiers))
    colors = [TIER_COLORS[t] for t in tiers["risk_tier"]]
    bars = ax1.bar(x, tiers["learners"], color=colors, width=0.55)
    for bar, (_, row) in zip(bars, tiers.iterrows()):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 12,
            f"{int(h)} users\n({row['actual_churn_rate_pct']:.0f}% churn)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(tiers["risk_tier"], fontsize=10)
    ax1.set_ylim(0, tiers["learners"].max() * 1.26)
    ax1.set_ylabel("Number of Enrolled Learners")
    ax1.set_title("Learner Risk Segmentation & Observed Churn Rate")

    # Panel B: Track x Cohort Type Churn Rate Heatmap
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=1.0,
        cbar_kws={"label": "Churn Rate (%)"},
        ax=ax2,
    )
    ax2.set_title("Churn Rate (%) by Internship Track x Cohort Format")
    ax2.set_xlabel("Cohort Structure")
    ax2.set_ylabel("")

    fig.suptitle("Churn Risk Stratification Across Internee.pk Cohorts", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = out_dir / "05_risk_tier_segmentation.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_retention_impact(retention: RetentionBundle, out_dir: Path) -> Path:
    ov = retention.overview
    interv = retention.intervention_summary.sort_values("at_risk_learners", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: At-Risk Learners by Primary Churn Driver
    y = np.arange(len(interv))
    ax1.barh(y, interv["at_risk_learners"], color="#0A66C2", height=0.62)
    for idx, (_, row) in enumerate(interv.iterrows()):
        ax1.text(
            row["at_risk_learners"] + 3,
            idx,
            f"{int(row['at_risk_learners'])} learners (avg risk {row['avg_churn_prob_pct']:.0f}%)",
            va="center",
            ha="left",
            fontsize=8.6,
            color="#1E293B",
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels(interv["primary_risk_driver"], fontsize=9.2)
    ax1.set_xlim(0, interv["at_risk_learners"].max() * 1.52)
    ax1.set_xlabel("At-Risk Learners Routed to Personalized Support")
    ax1.set_title("Personalized Support Queue by Primary Churn Trigger")

    # Panel B: Projected Churn Rate Reduction
    labels = ["Baseline Churn\n(No Intervention)", "Projected Churn\n(Personalized Support)"]
    rates = [ov["baseline_churn_rate_pct"], ov["projected_churn_rate_pct"]]
    b2 = ax2.bar(labels, rates, color=["#DC2626", "#16A34A"], width=0.5)
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=11.5)

    ax2.set_ylim(0, max(rates) * 1.28)
    ax2.set_ylabel("Platform Churn Rate (%)")
    ax2.set_title(f"Expected Impact: ~{ov['expected_learners_saved']} Learners Retained")
    ax2.annotate(
        f"-{ov['relative_churn_reduction_pct']:.1f}% relative churn drop",
        xy=(1, rates[1] + 4.4),
        xytext=(0.55, max(rates) * 0.96),
        arrowprops={"arrowstyle": "->", "color": "#16A34A", "lw": 1.8},
        fontsize=10.2,
        fontweight="bold",
        color="#15803D",
        ha="center",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#DCFCE7", "edgecolor": "#16A34A"},
    )

    fig.suptitle("Personalized Support Playbook & Projected Churn Reduction", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = out_dir / "06_personalized_retention_impact.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_all_charts(
    df: pd.DataFrame,
    training: TrainingBundle,
    retention: RetentionBundle,
    out_dir: Path,
) -> list[Path]:
    """Render all 6 churn analytics and modeling charts to PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_theme()
    return [
        _chart_behavioral_drivers(df, out_dir),
        _chart_roc_pr_curves(training, out_dir),
        _chart_confusion_and_metrics(training, out_dir),
        _chart_feature_importance(training, out_dir),
        _chart_risk_tier_segmentation(retention, out_dir),
        _chart_retention_impact(retention, out_dir),
    ]
