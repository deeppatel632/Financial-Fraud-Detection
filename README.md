# 💳 Financial Fraud Detection — Hybrid Imbalanced Learning Pipeline

> **Engineered a hybrid detection system to identify fraudulent transactions within a highly imbalanced dataset (0.172% fraud rate)**

---

## Architecture

```
Raw Data (284,807 txns · 0.172% fraud)
  │
  ├─► Feature Engineering
  │       log_amount   = log1p(Amount)      ← reduces right skew
  │       hour_of_day  = (Time // 3600) % 24
  │
  ├─► RobustScaler (fit on train only)
  │
  ├── TRAIN (80%) ──────────────────────────────────────────────────────┐
  │         │                                                           │
  │   Isolation Forest (300 trees, contamination=0.2%)                 │
  │         │  unsupervised — no labels used                           │
  │         │                                                           │
  │   Anomaly Scores → appended as feature: `if_anomaly_score`        │
  │         │                                                           │
  │       SMOTE (sampling_strategy=0.10 → 10% fraud rate)             │
  │         │                                                           │
  │       XGBoost (700 trees, lr=0.05, eval_metric=aucpr)             │
  │         └── early stopping on REAL imbalanced val set ────────────┘
  │
  └── TEST (20%) ──► XGBoost P(fraud)  +  IF anomaly score
                             │
                  Hybrid = 0.85·XGB_proba + 0.15·IF_score
                             │
                    Threshold Sweep (maximise F2-score)
                             │
                    Final Evaluation (PR-AUC, F2, CM)
```

---

## Dataset

**[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)** — Kaggle (mlg-ulb)

| Property | Value |
|---|---|
| Total transactions | 284,807 |
| Fraudulent | 492 (0.172%) |
| Features | V1–V28 (PCA), Time, Amount |
| Target | `Class` (1 = Fraud, 0 = Legit) |

The script **auto-downloads** the dataset on Kaggle. For local use, set up your Kaggle API token.

---

## Project Structure

```
fraud_detection/
├── main.py                        ← Local entry point
├── requirements.txt
├── fraud_detection_kaggle.ipynb   ← 🔑 Upload this to Kaggle
│
├── src/
│   ├── data_loader.py             ← Auto Kaggle/local dataset loading
│   ├── preprocessing.py           ← Feature engineering, scaling, SMOTE
│   ├── models.py                  ← Isolation Forest + XGBoost + Hybrid
│   ├── evaluation.py              ← Metrics, plots, threshold tuning
│   └── pipeline.py                ← End-to-end orchestration
│
├── plots/                         ← Generated visualisations (auto-created)
├── models/                        ← Saved model files (auto-created)
└── data/                          ← Downloaded dataset (auto-created locally)
```

---

## Quick Start

### Option A — Run on Kaggle (Recommended, Free GPU)

1. Go to [kaggle.com](https://www.kaggle.com) → **Code** → **New Notebook**
2. Click **File** → **Import Notebook** → upload `fraud_detection_kaggle.ipynb`
3. Add the dataset:
   - Click **+ Add Data** (right panel)
   - Search: `creditcardfraud` → click **Add**
4. Set accelerator: **Settings** → **Accelerator** → **GPU T4 x2** (or P100)
5. Click **Run All** ▶

> Total runtime: ~8–12 minutes on GPU

### Option B — Run Locally

```bash
# 1. Clone / download project
cd fraud_detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up Kaggle API (for auto-download)
#    Download kaggle.json from: https://www.kaggle.com/account
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# 4. Run
python main.py
```

---

## Key Design Decisions

### Why Isolation Forest + XGBoost (Hybrid)?
| Component | Role | Benefit |
|---|---|---|
| Isolation Forest | Unsupervised anomaly detection | Catches novel fraud patterns not in training labels |
| SMOTE | Synthetic minority oversampling | Creates realistic fraud samples to train on |
| XGBoost | Supervised classifier | High-accuracy, handles feature interactions |
| Hybrid scoring | Weighted ensemble | Better calibrated probabilities, higher PR-AUC |

### Why PR-AUC over ROC-AUC?
On a dataset with 0.17% positives, a model that predicts *all-negative* achieves:
- **Accuracy: 99.83%** ← useless
- **ROC-AUC: ~0.50** ← barely better
- **PR-AUC: ~0.002** ← correctly terrible

PR-AUC is the honest metric for imbalanced classification.

### Why F2 for threshold tuning?
F2 weights Recall twice as much as Precision. In fraud detection:
- **False Negative** = missed fraud → financial loss, customer harm
- **False Positive** = blocked legitimate txn → customer friction

Missing fraud is far more costly, so we optimise for Recall-weighted F2.

### Why SMOTE at 10% instead of 50%?
A 50% target (equal classes) generates large numbers of synthetic samples
far from real fraud patterns → overfitting. 10% target is a lighter touch
that improves learning without sacrificing generalisation.

---

## Output Files

| File | Description |
|---|---|
| `plots/eda.png` | Class distribution, amount dist, hour dist |
| `plots/feature_correlations.png` | Feature–fraud correlation bar chart |
| `plots/if_anomaly_scores.png` | IF score distribution by class |
| `plots/threshold_sweep.png` | Precision/Recall/F2 vs threshold |
| `plots/pr_and_confusion.png` | PR curves + confusion matrix |
| `plots/feature_importance.png` | XGBoost top-25 feature importances |
| `plots/xgb_training_history.png` | PR-AUC per boosting round |
| `models/isolation_forest.pkl` | Fitted Isolation Forest |
| `models/xgboost.pkl` | Fitted XGBoost |
| `models/scaler.pkl` | Fitted RobustScaler |

---
