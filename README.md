# Fraud Detection & Risk Scoring System

An end-to-end ML system that detects potentially fraudulent transactions, calibrates probability outputs, converts model risk into an interpretable 0–100 risk score, and applies business decision bands (APPROVE / REVIEW / BLOCK) with explainability.

## Why this matters

Fraud detection in fintech/e-commerce is not just classification. A deployable system needs:

- Imbalance-aware evaluation (PR-AUC, precision/recall tradeoffs)
- Probability calibration (decisions need meaningful probabilities)
- Risk scoring (0–100 ranking for triage)
- Decision policy thresholds (approve/review/block)
- Explainability (global + per-transaction)
- A UI to test and demonstrate the system

## System design

Raw transaction → Feature pipeline → Model → Calibration → Risk Score → Policy Decision → Explanation → UI

- Model: HistGradientBoostingClassifier
- Calibration: Isotonic regression to produce p_cal
- Risk score: percentile ranking of raw model risk using an ECDF mapping (0–100)
- Decision policy:
  - APPROVE: p_cal < t_review
  - REVIEW: t_review ≤ p_cal < t_block
  - BLOCK: p_cal ≥ t_block
- Explainability:
  - Global: permutation importance (PR-AUC drop)
  - Local: occlusion-based feature impact (Δ fraud probability)

## Dataset

Kaggle: Credit Card Fraud Detection (transactions) split into fraudTrain.csv and fraudTest.csv.

## Project structure

fraud-risk-scoring/
├── app/
│ └── app.py
├── data/
│ ├── raw/
│ └── processed/
├── docs/
│ └── business_risk_policy.md
├── models/
├── reports/
├── src/
│ ├── app/
│ ├── data/
│ ├── explain/
│ ├── features/
│ ├── models/
│ ├── risk/
│ └── utils/
├── requirements.txt
└── README.md

## Data & artifacts

This repo does not track large artifacts (datasets, trained models, generated reports).

To run locally:

1. Download `fraudTrain.csv` and `fraudTest.csv` and place them in `data/raw/`
2. Run the pipeline commands below to generate `data/processed/`, `models/`, and `reports/`

## Setup

python -m venv .venv  
source .venv/bin/activate  
pip install -r requirements.txt

## Run the dashboard

streamlit run app/app.py

## Test-set evaluation

python -m src.features.build_features_test  
python -m src.models.evaluate_test

## Screenshots

### Policy & Decision Overview

Shows calibrated probability, risk score, and decision bands (APPROVE / REVIEW / BLOCK) with business thresholds.

![Policy Overview](docs/screenshots/dashboard_policy.png)

---

### Explainability View

Global feature importance (permutation importance) and local per-transaction drivers showing Δ fraud probability.

![Explainability](docs/screenshots/dashboard_explainability.png)

---

### Manual Transaction Scoring

Allows manual input of transaction attributes to test model behavior, risk score, decision, and explanation.

![Manual Input](docs/screenshots/manual_input.png)
