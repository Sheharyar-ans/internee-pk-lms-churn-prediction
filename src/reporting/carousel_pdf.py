"""Build an 8-slide 1:1 square swipeable LinkedIn Carousel PDF for LMS Churn Prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.models.trainer import TrainingBundle
from src.retention.playbook import RetentionBundle

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

BG_LIGHT = "#F8FAFC"
BG_DARK = "#0F172A"
CARD_WHITE = "#FFFFFF"
BORDER_SUBTLE = "#E2E8F0"
TEXT_PRIMARY = "#0F172A"
TEXT_SECONDARY = "#475569"
TEXT_MUTED = "#64748B"
ACCENT_GREEN = "#16A34A"
ACCENT_BLUE = "#0A66C2"
ACCENT_RED = "#DC2626"
ACCENT_PURPLE = "#6D28D9"
ACCENT_AMBER = "#D97706"


def _add_footer(ax: plt.Axes, slide_num: int, total_slides: int, dark: bool = False) -> None:
    line_col = "#1E293B" if dark else BORDER_SUBTLE
    txt_col = "#94A3B8" if dark else TEXT_MUTED
    bar_bg = "#1E293B" if dark else "#E2E8F0"
    bar_fg = "#22C55E" if dark else ACCENT_GREEN

    ax.plot([0.06, 0.94], [0.075, 0.075], color=line_col, lw=1.0)
    ax.text(0.06, 0.042, "Internee.pk  |  LMS Churn Prediction & Personalized Retention", fontsize=10.5, color=txt_col, ha="left", va="center", fontweight="medium")

    bar_x, bar_y, bar_w, bar_h = 0.64, 0.038, 0.19, 0.009
    ax.add_patch(patches.FancyBboxPatch((bar_x, bar_y), bar_w, bar_h, boxstyle="round,pad=0.002", facecolor=bar_bg, edgecolor="none"))
    ax.add_patch(patches.FancyBboxPatch((bar_x, bar_y), bar_w * (slide_num / total_slides), bar_h, boxstyle="round,pad=0.002", facecolor=bar_fg, edgecolor="none"))
    ax.text(0.94, 0.042, f"{slide_num:02d} / {total_slides:02d}", fontsize=10.5, color=txt_col, ha="right", va="center", fontweight="bold")


def _create_base_figure(bg_color: str = BG_LIGHT) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(10.8, 10.8), dpi=150, facecolor=bg_color)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=bg_color)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def _build_cover_slide(training: TrainingBundle, retention: RetentionBundle, total_slides: int) -> plt.Figure:
    ov = retention.overview
    best_row = training.model_comparison[training.model_comparison["model"] == training.best_model_name].iloc[0]
    fig, ax = _create_base_figure(BG_DARK)

    ax.add_patch(patches.Rectangle((0.06, 0.90), 0.12, 0.008, facecolor="#22C55E", edgecolor="none"))
    ax.text(0.06, 0.86, "PREDICTIVE ANALYTICS  •  LMS CHURN MODELING", fontsize=11.5, color="#4ADE80", fontweight="bold", ha="left", va="center")

    ax.text(
        0.06,
        0.73,
        "Predicting Learner Churn\n& Triggering Personalized\nSupport on LMS Data",
        fontsize=35,
        color="#FFFFFF",
        fontweight="bold",
        ha="left",
        va="center",
        linespacing=1.18,
    )

    ax.text(
        0.06,
        0.54,
        "Analyzing login cadence, course progress, missed assignments,\n"
        "and mentor interactions with Random Forest and Gradient Boosting\n"
        "to flag at-risk interns before they drop out.",
        fontsize=14.2,
        color="#CBD5E1",
        ha="left",
        va="center",
        linespacing=1.45,
    )

    cards = [
        (f"{best_row['test_roc_auc']:.3f}", "Test ROC-AUC", training.best_model_name, "#22C55E"),
        (f"{ov['total_learners']:,}", "LMS Learners", f"Baseline Churn: {ov['baseline_churn_rate_pct']:.1f}%", "#38BDF8"),
        (f"-{ov['relative_churn_reduction_pct']:.0f}%", "Projected Churn Drop", f"~{ov['expected_learners_saved']} Learners Saved", "#F472B6"),
    ]
    card_w = 0.275
    gap = 0.0275
    for idx, (val, label, sub, accent) in enumerate(cards):
        cx = 0.06 + idx * (card_w + gap)
        ax.add_patch(
            patches.FancyBboxPatch(
                (cx, 0.23),
                card_w,
                0.20,
                boxstyle="round,pad=0.012,rounding_size=0.018",
                facecolor="#1E293B",
                edgecolor="#334155",
                linewidth=1.2,
            )
        )
        ax.add_patch(patches.Rectangle((cx + 0.02, 0.405), 0.06, 0.006, facecolor=accent, edgecolor="none"))
        ax.text(cx + 0.022, 0.35, val, fontsize=25, color="#FFFFFF", fontweight="bold", ha="left", va="center")
        ax.text(cx + 0.022, 0.295, label, fontsize=11.5, color="#E2E8F0", fontweight="semibold", ha="left", va="center")
        ax.text(cx + 0.022, 0.258, sub, fontsize=9.8, color="#94A3B8", ha="left", va="center")

    ax.text(0.06, 0.135, "Built with Python, Scikit-Learn (Random Forest & Gradient Boosting), Pandas & SciPy", fontsize=11.0, color="#94A3B8", ha="left", va="center")
    ax.text(0.94, 0.135, "Swipe to explore ->", fontsize=12, color="#4ADE80", fontweight="bold", ha="right", va="center")
    _add_footer(ax, 1, total_slides, dark=True)
    return fig


def _build_chart_slide(
    slide_num: int,
    total_slides: int,
    kicker: str,
    headline: str,
    subtext: str,
    chart_path: Path,
    takeaways: list[tuple[str, str]],
    accent_color: str = ACCENT_GREEN,
) -> plt.Figure:
    fig, ax = _create_base_figure(BG_LIGHT)
    ax.add_patch(patches.Rectangle((0.06, 0.935), 0.045, 0.006, facecolor=accent_color, edgecolor="none"))
    ax.text(0.118, 0.938, kicker.upper(), fontsize=10.5, color=accent_color, fontweight="bold", ha="left", va="center")
    ax.text(0.06, 0.885, headline, fontsize=21.2, color=TEXT_PRIMARY, fontweight="bold", ha="left", va="top", linespacing=1.18)
    ax.text(0.06, 0.798, subtext, fontsize=12.0, color=TEXT_SECONDARY, ha="left", va="top", linespacing=1.38)

    card_x, card_y, card_w, card_h = 0.055, 0.255, 0.89, 0.475
    ax.add_patch(
        patches.FancyBboxPatch(
            (card_x, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.008,rounding_size=0.016",
            facecolor=CARD_WHITE,
            edgecolor=BORDER_SUBTLE,
            linewidth=1.3,
        )
    )

    img = mpimg.imread(str(chart_path))
    img_h, img_w = img.shape[:2]
    img_aspect = img_w / img_h
    pad_x, pad_y = 0.02, 0.018
    avail_w = card_w - 2 * pad_x
    avail_h = card_h - 2 * pad_y
    if img_aspect > (avail_w / avail_h):
        draw_w = avail_w
        draw_h = avail_w / img_aspect
    else:
        draw_h = avail_h
        draw_w = avail_h * img_aspect

    img_ax = fig.add_axes([card_x + (card_w - draw_w) / 2, card_y + (card_h - draw_h) / 2, draw_w, draw_h])
    img_ax.imshow(img, interpolation="lanczos")
    img_ax.axis("off")

    box_gap = 0.025
    box_w = (0.89 - box_gap * (len(takeaways) - 1)) / len(takeaways)
    for idx, (title, body) in enumerate(takeaways):
        bx = 0.055 + idx * (box_w + box_gap)
        ax.add_patch(
            patches.FancyBboxPatch(
                (bx, 0.112),
                box_w,
                0.112,
                boxstyle="round,pad=0.006,rounding_size=0.012",
                facecolor=CARD_WHITE,
                edgecolor=BORDER_SUBTLE,
                linewidth=1.1,
            )
        )
        ax.add_patch(patches.Rectangle((bx + 0.012, 0.125), 0.005, 0.086, facecolor=accent_color, edgecolor="none"))
        ax.text(bx + 0.028, 0.197, title, fontsize=11, color=TEXT_PRIMARY, fontweight="bold", ha="left", va="center")
        ax.text(bx + 0.028, 0.168, body, fontsize=10.0, color=TEXT_SECONDARY, ha="left", va="top", linespacing=1.32)

    _add_footer(ax, slide_num, total_slides, dark=False)
    return fig


def _build_closing_slide(training: TrainingBundle, retention: RetentionBundle, total_slides: int) -> plt.Figure:
    ov = retention.overview
    fig, ax = _create_base_figure(BG_DARK)

    ax.add_patch(patches.Rectangle((0.06, 0.905), 0.10, 0.008, facecolor="#22C55E", edgecolor="none"))
    ax.text(0.06, 0.87, "RETENTION PLAYBOOK & OPERATIONAL DEPLOYMENT", fontsize=11.5, color="#4ADE80", fontweight="bold", ha="left", va="center")
    ax.text(0.06, 0.81, "Turning Churn Predictions Into\nTargeted Learner Support", fontsize=27, color="#FFFFFF", fontweight="bold", ha="left", va="top", linespacing=1.2)

    actions = [
        (
            "01",
            "Automate Weekly Batch Risk Scoring",
            f"Run the serialized {training.best_model_name} pipeline every Sunday night on LMS logs\n"
            "to rank every enrolled intern into Critical, High, Medium, or Low risk tiers.",
            "#38BDF8",
        ),
        (
            "02",
            "Trigger Driver-Specific Outreach (Not Generic Emails)",
            "Match each flagged learner to their exact warning trigger: 1-on-1 mentor check-in\n"
            "for 14+ day inactivity, micro-extensions for missed tasks, clinics for low quizzes.",
            "#4ADE80",
        ),
        (
            "03",
            "Prioritize Self-Paced & Mobile-Only Cohorts",
            "Self-paced learners with zero mentor touches show the highest drop-off risk;\n"
            "pair them into small peer accountability pods during Week 2 of onboarding.",
            "#A78BFA",
        ),
        (
            "04",
            "Track Cohort Save Rate & Calibrate Monthly",
            f"Targeting Critical & High-risk tiers projects ~{ov['expected_learners_saved']} saved learners\n"
            f"(-{ov['relative_churn_reduction_pct']:.1f}% relative churn reduction). Retrain quarterly on live outcomes.",
            "#F59E0B",
        ),
    ]

    y_top = 0.695
    step = 0.122
    for idx, (num, title, desc, col) in enumerate(actions):
        cy = y_top - idx * step
        ax.add_patch(
            patches.FancyBboxPatch(
                (0.06, cy - 0.088),
                0.88,
                0.098,
                boxstyle="round,pad=0.008,rounding_size=0.014",
                facecolor="#1E293B",
                edgecolor="#334155",
                linewidth=1.1,
            )
        )
        ax.text(0.088, cy - 0.039, num, fontsize=19, color=col, fontweight="bold", ha="left", va="center")
        ax.text(0.155, cy - 0.018, title, fontsize=13.2, color="#FFFFFF", fontweight="bold", ha="left", va="center")
        ax.text(0.155, cy - 0.044, desc, fontsize=10.4, color="#CBD5E1", ha="left", va="top", linespacing=1.35)

    ax.add_patch(
        patches.FancyBboxPatch(
            (0.06, 0.112),
            0.88,
            0.058,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor="#0B2918",
            edgecolor="#22C55E",
            linewidth=1.2,
        )
    )
    ax.text(
        0.50,
        0.141,
        "Full Python Pipeline, Models & Playbook: github.com/Sheharyar-ans/internee-pk-lms-churn-prediction",
        fontsize=10.6,
        color="#86EFAC",
        fontweight="semibold",
        ha="center",
        va="center",
    )

    _add_footer(ax, total_slides, total_slides, dark=True)
    return fig


def build_linkedin_carousel_pdf(
    training: TrainingBundle,
    retention: RetentionBundle,
    charts_dir: Path | None = None,
    output_pdf: Path | None = None,
    preview_dir: Path | None = None,
) -> Path:
    """Compile all 6 churn prediction charts into an 8-slide 1:1 LinkedIn Carousel PDF."""
    charts_path = charts_dir or (PROJECT_ROOT / "outputs" / "charts")
    pdf_path = output_pdf or (PROJECT_ROOT / "outputs" / "reports" / "internee_lms_churn_carousel.pdf")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)

    ov = retention.overview
    best_row = training.model_comparison[training.model_comparison["model"] == training.best_model_name].iloc[0]
    top_feat = training.feature_importance.iloc[0]["feature"].replace("_", " ").title()
    second_feat = training.feature_importance.iloc[1]["feature"].replace("_", " ").title()

    slides_spec: list[dict[str, Any]] = [
        {
            "kicker": "01  •  LMS Behavior Analysis",
            "headline": "Churned Learners Show Clear Early Drops\nin Logins, Progress & Task Completion",
            "subtext": "Comparing weekly login frequency, inactivity gaps, course completion, and missed tasks across 1,200 learners.",
            "chart": charts_path / "01_behavioral_churn_drivers.png",
            "accent": ACCENT_RED,
            "takeaways": [
                ("Inactivity Is an Early Alarm", "Churned users go significantly longer\nbetween logins before leaving."),
                ("Compounding Task Friction", "Missed assignments and stalled course\ncompletion reinforce drop-off risk."),
            ],
        },
        {
            "kicker": "02  •  Model Discrimination",
            "headline": f"{training.best_model_name} Leads on Both\nROC-AUC and Precision-Recall Curves",
            "subtext": "Evaluating Random Forest, Gradient Boosting, and Logistic Regression on a stratified 20% holdout set (n = 240).",
            "chart": charts_path / "02_model_performance_roc_pr.png",
            "accent": ACCENT_BLUE,
            "takeaways": [
                (f"ROC-AUC: {best_row['test_roc_auc']:.3f}", f"5-fold CV ROC-AUC averaged {best_row['cv_roc_auc_mean']:.3f}\nconfirming strong generalization."),
                (f"PR-AUC: {best_row['test_pr_auc']:.3f}", "High precision-recall balance ensures\nretention teams avoid false alarms."),
            ],
        },
        {
            "kicker": "03  •  Error & Threshold Tuning",
            "headline": f"Tuned Decision Threshold ({training.optimal_threshold:.2f}) Maximizes\nF1-Score and Churner Recall",
            "subtext": "Confusion matrix for the winning classifier alongside holdout metric benchmarks across all three models.",
            "chart": charts_path / "03_confusion_matrix_and_metrics.png",
            "accent": ACCENT_PURPLE,
            "takeaways": [
                (f"F1: {best_row['f1_score']:.3f} | Recall: {best_row['recall']:.3f}", "Catches the majority of leaving interns\nwhile keeping outreach focused."),
                (f"Brier Score: {best_row['brier_score']:.3f}", "Well-calibrated probabilities support\nreliable risk-tier prioritization."),
            ],
        },
        {
            "kicker": "04  •  Feature Importance",
            "headline": "Inactivity, Missed Tasks & Login Decay\nDrive Most Predictive Power",
            "subtext": "Holdout permutation importance showing ROC-AUC drop when each behavioral signal is shuffled.",
            "chart": charts_path / "04_feature_importance_drivers.png",
            "accent": ACCENT_GREEN,
            "takeaways": [
                ("Top 2 Model Signals", f"{top_feat} and {second_feat}\nrank highest in predictive lift."),
                ("Actionable Diagnostics", "Every top predictor maps directly to\na concrete LMS support action."),
            ],
        },
        {
            "kicker": "05  •  Risk Stratification",
            "headline": "Self-Paced Cohorts Carry Higher Risk\nThan Mentor-Led Tracks",
            "subtext": "Stratifying all 1,200 learners into four probability risk tiers and mapping churn across tracks and cohorts.",
            "chart": charts_path / "05_risk_tier_segmentation.png",
            "accent": ACCENT_AMBER,
            "takeaways": [
                (f"{ov['critical_learners']} Critical & {ov['high_risk_learners']} High Risk", "Concentrates mentor attention where\nactual churn risk is highest."),
                ("Cohort Structure Matters", "Mentor-led cohorts consistently retain\nlearners better than self-paced tracks."),
            ],
        },
        {
            "kicker": "06  •  Personalized Support Impact",
            "headline": f"Tailored Interventions Project a {ov['relative_churn_reduction_pct']:.1f}%\nRelative Drop in Platform Churn",
            "subtext": "Routing each at-risk learner to a specific support play based on their dominant behavioral risk trigger.",
            "chart": charts_path / "06_personalized_retention_impact.png",
            "accent": ACCENT_GREEN,
            "takeaways": [
                (f"Churn: {ov['baseline_churn_rate_pct']:.1f}% -> {ov['projected_churn_rate_pct']:.1f}%", f"Conservative save rates retain an\nestimated ~{ov['expected_learners_saved']} learners per cycle."),
                ("Zero Generic Blasts", "Every intern receives support matched\nto inactivity, tasks, quizzes, or tickets."),
            ],
        },
    ]

    total_slides = len(slides_spec) + 2

    with PdfPages(pdf_path) as pdf:
        fig = _build_cover_slide(training, retention, total_slides)
        pdf.savefig(fig, dpi=150)
        if preview_dir:
            fig.savefig(preview_dir / "slide_01_cover.png", dpi=120)
        plt.close(fig)

        for offset, spec in enumerate(slides_spec, start=2):
            fig = _build_chart_slide(
                slide_num=offset,
                total_slides=total_slides,
                kicker=spec["kicker"],
                headline=spec["headline"],
                subtext=spec["subtext"],
                chart_path=spec["chart"],
                takeaways=spec["takeaways"],
                accent_color=spec["accent"],
            )
            pdf.savefig(fig, dpi=150)
            if preview_dir:
                fig.savefig(preview_dir / f"slide_{offset:02d}.png", dpi=120)
            plt.close(fig)

        fig = _build_closing_slide(training, retention, total_slides)
        pdf.savefig(fig, dpi=150)
        if preview_dir:
            fig.savefig(preview_dir / f"slide_{total_slides:02d}_closing.png", dpi=120)
        plt.close(fig)

        info = pdf.infodict()
        info["Title"] = "Internee.pk LMS User Churn Prediction & Retention - LinkedIn Carousel"
        info["Author"] = "Internee.pk LMS Churn Prediction Pipeline"

    return pdf_path
