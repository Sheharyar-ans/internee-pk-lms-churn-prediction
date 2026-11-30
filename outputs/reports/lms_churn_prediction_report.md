# Internee.pk LMS User Churn Prediction & Personalized Retention Report

> **Generated:** 2026-11-30 17:13 UTC | **Selected Model:** `Random Forest` | **Learners Analyzed:** `1,200`

---

## 1. Executive Summary

| KPI | Value |
| --- | --- |
| Total LMS Learners Analyzed | **1,200** |
| Baseline Platform Churn Rate | **39.17%** (470 learners) |
| Winning Classifier | **Random Forest** (Threshold = `0.52`) |
| Holdout Test ROC-AUC / PR-AUC | **0.964 / 0.954** |
| Holdout F1-Score / Recall / Precision | **0.881 / 0.904 / 0.859** |
| Critical + High-Risk Learners Flagged | **466** (392 Critical, 74 High) |
| Projected Churn Rate After Personalized Support | **24.71%** (~**173** learners saved, **-36.9%** relative churn) |

---

## 2. Behavioral Analysis: Churned vs. Retained Learners

| LMS Behavioral Metric | Retained Avg | Churned Avg | Delta vs Retained (%) |
| --- | --- | --- | --- |
| Login Frequency (per week) | 5.07 | 2.44 | -51.90 |
| Days Since Last Login | 9.83 | 19.74 | 100.90 |
| 14-Day Login Momentum (%) | 25.97 | -11.46 | -144.10 |
| Avg Session Duration (min) | 49.91 | 30.70 | -38.50 |
| Course Completion (%) | 72.34 | 39.36 | -45.60 |
| Video Watch Ratio | 0.680 | 0.350 | -48.30 |
| Assignments Missed | 1.60 | 4.03 | 152.00 |
| Assignment Completion Rate | 0.720 | 0.340 | -52.80 |
| Quiz Avg Score (%) | 79.61 | 58.73 | -26.20 |
| Mentor Interactions | 4.28 | 2.06 | -51.90 |
| Support Tickets Opened | 0.790 | 1.71 | 117.30 |
| Composite Engagement Index | 71.07 | 36.52 | -48.60 |

![Behavioral Churn Drivers](../charts/01_behavioral_churn_drivers.png)

---

## 3. Model Comparison (Random Forest vs. Gradient Boosting vs. Baseline)

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | F1-Score | Precision | Recall | Brier Score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.965 | 0.968 | 0.959 | 0.885 | 0.910 | 0.862 | 0.073 |
| Random Forest | 0.959 | 0.964 | 0.954 | 0.881 | 0.859 | 0.904 | 0.078 |
| Gradient Boosting | 0.954 | 0.963 | 0.953 | 0.883 | 0.845 | 0.925 | 0.075 |

![ROC and PR Curves](../charts/02_model_performance_roc_pr.png)

![Confusion Matrix and Metrics](../charts/03_confusion_matrix_and_metrics.png)

---

## 4. Top Churn Predictors (Permutation Feature Importance)

| Predictor Feature | Permutation ROC-AUC Drop | Std Dev |
| --- | --- | --- |
| Engagement Index | 0.019 | 0.006 |
| Days Since Last Login | 0.006 | 0.002 |
| Assignment Completion Rate | 0.006 | 0.002 |
| Login Freq Per Week | 0.005 | 0.002 |
| Login Trend Last 14D | 0.005 | 0.002 |
| Course Completion Pct | 0.004 | 0.002 |
| Assignments Missed | 0.003 | 0.001 |
| Video Watch Ratio | 0.002 | 0.002 |
| Quiz Avg Score | 0.002 | 0.001 |
| Avg Session Duration Min | 0.001 | 0.001 |

![Feature Importance Drivers](../charts/04_feature_importance_drivers.png)

---

## 5. Learner Risk Tiering & Cohort Vulnerability

| Risk Tier | Learners | Pool Share (%) | Avg Risk Prob (%) | Observed Churn (%) | Avg Logins / Wk | Avg Completion (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Critical | 392 | 32.70 | 93.00 | 98.00 | 2.11 | 35.30 |
| High | 74 | 6.20 | 64.30 | 71.60 | 3.55 | 53.60 |
| Medium | 89 | 7.40 | 45.20 | 30.30 | 3.78 | 56.30 |
| Low | 645 | 53.80 | 7.30 | 0.900 | 5.30 | 75.20 |

![Risk Tier Segmentation](../charts/05_risk_tier_segmentation.png)

---

## 6. Personalized Support Playbook & Expected Retention Lift

| Primary Risk Driver | Personalized Support Action | At-Risk Learners | Avg Risk (%) | Observed Churners |
| --- | --- | --- | --- | --- |
| Missed Assignment Backlog | Offer 48-hour micro-deadline extension + starter boilerplate & peer buddy pairing | 345 | 84.90 | 305 |
| Extended Inactivity (14+ Days) | Trigger 1-on-1 mentor WhatsApp/call check-in + send 15-min quick-win re-entry task | 82 | 70.70 | 54 |
| Unresolved Support Friction | Escalate open LMS tickets to priority technical support within 12 hours | 47 | 78.00 | 37 |
| Isolated Self-Paced Learner | Auto-enroll into peer Discord/Slack accountability pod + mentor office hours | 42 | 78.30 | 35 |
| Low Concept / Quiz Mastery | Unlock remedial recap playlist + invite to weekly live doubt-clearing clinic | 25 | 87.00 | 22 |
| Drop in 14-Day Login Momentum | Send personalized progress milestone nudge + weekly study schedule reminder | 13 | 75.00 | 10 |
| General Engagement Slowdown | Send tailored mentor check-in message with upcoming milestone checklist | 1 | 64.70 | 1 |

![Personalized Retention Impact](../charts/06_personalized_retention_impact.png)

---

## 7. Priority Intervention Queue (Top 8 Highest-Risk Learners)

| User ID | Track | Cohort | Tier | Churn Prob | Days Inactive | Missed Tasks | Primary Driver |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LMS-0571 | Full-Stack Web (MERN) | Self-Paced | Critical | 1.00 | 27 | 8 | Missed Assignment Backlog |
| LMS-0633 | Data Science & Analytics | Self-Paced | Critical | 1.00 | 27 | 6 | Missed Assignment Backlog |
| LMS-0827 | AI & Machine Learning | University-Partner | Critical | 1.00 | 24 | 4 | Missed Assignment Backlog |
| LMS-0550 | Full-Stack Web (MERN) | Self-Paced | Critical | 1.00 | 23 | 8 | Missed Assignment Backlog |
| LMS-0333 | Backend Python | Self-Paced | Critical | 1.00 | 30 | 7 | Missed Assignment Backlog |
| LMS-0090 | AI & Machine Learning | Self-Paced | Critical | 1.00 | 21 | 8 | Missed Assignment Backlog |
| LMS-1032 | Backend Python | Self-Paced | Critical | 1.00 | 25 | 7 | Missed Assignment Backlog |
| LMS-1035 | Full-Stack Web (MERN) | Self-Paced | Critical | 1.00 | 27 | 3 | Extended Inactivity (14+ Days) |
