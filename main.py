"""CLI entrypoint for Internee.pk LMS User Churn Prediction & Retention Pipeline.

Usage:
    python main.py --mode demo
    python main.py --mode files --data path/to/lms_activity.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from src.config import ChurnConfig
from src.data import generate_lms_engagement_dataset, load_lms_dataset
from src.features import engineer_behavioral_features
from src.models import train_and_evaluate_models
from src.reporting import build_linkedin_carousel_pdf, write_churn_report
from src.retention import build_retention_playbook
from src.visualization import generate_all_charts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("internee-lms-churn")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Internee.pk LMS User Churn Prediction & Personalized Retention Pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "files"],
        default="demo",
        help="'demo' generates realistic LMS telemetry; 'files' loads from --data CSV.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to external LMS activity CSV (required when --mode files).",
    )
    parser.add_argument(
        "--users",
        type=int,
        default=1200,
        help="Number of demo LMS learners to generate (default: 1200).",
    )
    parser.add_argument(
        "--skip-charts",
        action="store_true",
        help="Skip Matplotlib chart and LinkedIn carousel PDF generation.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = ChurnConfig()
    cfg.ensure_directories()

    # 1. Load or Generate LMS Engagement Logs
    if args.mode == "demo":
        logger.info("Generating realistic Internee.pk LMS engagement dataset (%d learners)...", args.users)
        raw_df = generate_lms_engagement_dataset(n_users=args.users, seed=cfg.random_seed)
    else:
        if not args.data:
            raise ValueError("--data path is required when running with --mode files.")
        raw_df = load_lms_dataset(args.data)

    raw_df.to_csv(cfg.raw_data_dir / "lms_user_activity.csv", index=False)

    # 2. Behavioral Feature Engineering
    featured_df = engineer_behavioral_features(raw_df)
    featured_df.to_csv(cfg.processed_data_dir / "lms_features_engineered.csv", index=False)

    # 3. Train & Evaluate Random Forest, Gradient Boosting & Baseline
    logger.info("Training Random Forest, Gradient Boosting, and Logistic Regression (5-fold CV)...")
    model_artifact = cfg.models_dir / "best_churn_model.joblib"
    training = train_and_evaluate_models(featured_df, config=cfg, save_model_path=model_artifact)
    logger.info("Winning model: %s (saved to %s)", training.best_model_name, model_artifact)

    # 4. Build Personalized Retention Playbook & Risk Tiers
    retention = build_retention_playbook(training.scored_dataset, config=cfg)

    # Persist processed & analytical tables
    retention.enriched_learners.to_csv(cfg.processed_data_dir / "scored_learners_with_playbook.csv", index=False)
    training.model_comparison.to_csv(cfg.tables_dir / "model_comparison.csv", index=False)
    training.feature_importance.to_csv(cfg.tables_dir / "feature_importance.csv", index=False)
    training.behavioral_summary.to_csv(cfg.tables_dir / "behavioral_summary.csv", index=False)
    retention.risk_tier_summary.to_csv(cfg.tables_dir / "risk_tier_summary.csv", index=False)
    retention.intervention_summary.to_csv(cfg.tables_dir / "intervention_summary.csv", index=False)
    retention.high_risk_action_list.to_csv(cfg.tables_dir / "priority_intervention_queue.csv", index=False)
    (cfg.tables_dir / "retention_overview.json").write_text(
        json.dumps(retention.overview, indent=2), encoding="utf-8"
    )

    # 5. Charts, LinkedIn Carousel PDF & Executive Report
    if not args.skip_charts:
        charts = generate_all_charts(featured_df, training, retention, cfg.charts_dir)
        logger.info("Generated %d charts in %s", len(charts), cfg.charts_dir)
        pdf_path = build_linkedin_carousel_pdf(
            training=training,
            retention=retention,
            charts_dir=cfg.charts_dir,
            output_pdf=cfg.reports_dir / "internee_lms_churn_carousel.pdf",
        )
        logger.info("Generated LinkedIn Carousel PDF at %s", pdf_path)

    report_path = write_churn_report(
        training=training,
        retention=retention,
        report_path=cfg.reports_dir / "lms_churn_prediction_report.md",
    )
    logger.info("Generated Churn Prediction Report at %s", report_path)

    best_row = training.model_comparison[training.model_comparison["model"] == training.best_model_name].iloc[0]
    ov = retention.overview
    print("\n" + "=" * 68)
    print(" INTERNEE.PK LMS CHURN PREDICTION PIPELINE COMPLETE")
    print("=" * 68)
    print(f" Learners Analyzed : {ov['total_learners']:,} (Baseline Churn: {ov['baseline_churn_rate_pct']:.2f}%)")
    print(f" Winning Model     : {training.best_model_name} (Threshold: {training.optimal_threshold:.2f})")
    print(f" Holdout Metrics   : ROC-AUC = {best_row['test_roc_auc']:.3f} | PR-AUC = {best_row['test_pr_auc']:.3f} | F1 = {best_row['f1_score']:.3f} | Recall = {best_row['recall']:.3f}")
    print(f" Risk Tiers        : {ov['critical_learners']} Critical | {ov['high_risk_learners']} High | {ov['medium_risk_learners']} Medium | {ov['low_risk_learners']} Low")
    print(f" Projected Impact  : {ov['baseline_churn_rate_pct']:.1f}% -> {ov['projected_churn_rate_pct']:.1f}% (~{ov['expected_learners_saved']} saved, -{ov['relative_churn_reduction_pct']:.1f}%)")
    print(f" Report            : {report_path}")
    print("=" * 68 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
