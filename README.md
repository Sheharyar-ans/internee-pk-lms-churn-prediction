# Internee.pk LMS User Churn Prediction & Personalized Retention

An end-to-end machine learning and behavioral analytics pipeline built to predict which learners are likely to leave the Internee.pk LMS platform and trigger driver-specific personalized support before drop-off occurs.

---

## Objective

- **Analyze LMS User Behavior:** Measure weekly login frequency, inactivity gaps, 14-day login momentum, course completion, video watch ratios, missed assignments, quiz scores, mentor interactions, and support ticket friction.
- **Predict Churn Risk:** Train, cross-validate (5-fold stratified CV), and benchmark **Random Forest**, **Gradient Boosting**, and **Logistic Regression** with holdout ROC-AUC, PR-AUC, F1-score, calibration (Brier Score), and permutation feature importance.
- **Reduce Churn via Personalized Support:** Segment learners into `Critical`, `High`, `Medium`, and `Low` risk tiers, diagnose each learner's primary behavioral warning trigger, and route them to tailored interventions (1-on-1 mentor check-ins, micro-deadline extensions, remedial clinics, or priority ticket escalation).

---

## Project Structure

```text
lms-churn-prediction/
├── main.py                                           # CLI pipeline entrypoint (demo LMS logs or external CSV)
├── requirements.txt                                  # Python dependencies
├── src/
│   ├── config.py                                     # Split settings, risk thresholds, save-rate assumptions
│   ├── data/
│   │   └── lms_generator.py                          # Realistic 1,200-learner LMS activity dataset & CSV loader
│   ├── features/
│   │   └── engineering.py                            # Behavioral KPIs + leak-free ColumnTransformer preprocessor
│   ├── models/
│   │   └── trainer.py                                # Random Forest, Gradient Boosting & Logistic Regression trainer
│   ├── retention/
│   │   └── playbook.py                               # Risk tiering, individual risk diagnosis & ROI simulator
│   ├── visualization/
│   │   └── charts.py                                 # 6 publication-ready (300 DPI) evaluation & retention charts
│   └── reporting/
│       ├── report_generator.py                       # Markdown executive churn report
│       └── carousel_pdf.py                           # 8-slide 1:1 square LinkedIn swipeable carousel PDF
├── data/
│   ├── raw/                                          # Raw LMS engagement activity CSV
│   └── processed/                                    # Engineered features & scored learner playbook CSVs
├── outputs/
│   ├── models/                                       # Serialized winning classifier (best_churn_model.joblib)
│   ├── charts/                                       # 6 PNG evaluation & behavioral charts
│   ├── tables/                                       # Model benchmark, feature importance & priority action queue CSVs
│   └── reports/
│       ├── lms_churn_prediction_report.md            # Executive Markdown report
│       └── internee_lms_churn_carousel.pdf           # 8-slide LinkedIn swipeable carousel PDF
└── tests/
    └── test_pipeline.py                              # Pytest suite covering features, models, playbook & outputs
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run on Built-in 1,200-Learner LMS Dataset
```bash
python main.py --mode demo
```

### 3. Run on External LMS Engagement Logs (CSV)
```bash
python main.py --mode files --data path/to/lms_activity.csv
```

### 4. Run Automated Tests
```bash
python -m pytest -v
```

---

## Benchmark Results (1,200 LMS Learners | 80/20 Stratified Holdout)

| Model | Holdout ROC-AUC | Holdout PR-AUC | F1-Score | Recall |
| --- | --- | --- | --- | --- |
| **Random Forest (Selected)** | **0.964** | **0.954** | **0.881** | **0.904** |
| **Gradient Boosting** | 0.963 | 0.953 | 0.883 | 0.925 |
| **Logistic Regression (Baseline)** | 0.968 | 0.959 | 0.885 | 0.862 |

- **Top Predictive Signals (Permutation Importance):** Composite Engagement Index, Days Since Last Login, Assignment Completion Rate, Weekly Login Frequency, and 14-Day Login Momentum.
- **Risk Segmentation:** `392 Critical` | `74 High` | `89 Medium` | `645 Low`.
- **Projected Retention Impact:** Routing at-risk learners to trigger-specific personalized support reduces projected platform churn from **39.2% to 24.7%** (**~173 learners saved**, **-36.9% relative drop**).

---

## Generated Deliverables & Visual Highlights

- **Executive Churn Report:** [`outputs/reports/lms_churn_prediction_report.md`](outputs/reports/lms_churn_prediction_report.md)
- **LinkedIn Swipeable Carousel PDF:** [`outputs/reports/internee_lms_churn_carousel.pdf`](outputs/reports/internee_lms_churn_carousel.pdf)
- **Priority Retention Queue CSV:** [`outputs/tables/priority_intervention_queue.csv`](outputs/tables/priority_intervention_queue.csv)
- **Serialized Model Artifact:** [`outputs/models/best_churn_model.joblib`](outputs/models/best_churn_model.joblib)

![LMS Behavioral Churn Drivers](outputs/charts/01_behavioral_churn_drivers.png)

![ROC and Precision-Recall Curves](outputs/charts/02_model_performance_roc_pr.png)

![Confusion Matrix and Holdout Metrics](outputs/charts/03_confusion_matrix_and_metrics.png)

![Top 12 Permutation Feature Importances](outputs/charts/04_feature_importance_drivers.png)

![Risk Tier Segmentation and Cohort Churn](outputs/charts/05_risk_tier_segmentation.png)

![Personalized Retention Playbook Impact](outputs/charts/06_personalized_retention_impact.png)
