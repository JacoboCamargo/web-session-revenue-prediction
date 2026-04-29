# Web Session Revenue & Sign-up Prediction

> End-to-end machine learning pipeline that predicts per-session **revenue** (regression) and **sign-up probability** (classification) from web behavior data, comparing Linear Regression, KNN, Random Forest, Logistic Regression and XGBoost.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-EB6F22)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

---

## Problem Statement

How do **device model**, **operating system**, and **time spent on page** affect a company's revenue per session, and which users are most likely to sign up?

The project answers two business-relevant questions:

1. **Regression** — Predict expected revenue per session (`Revenue`) to prioritize high-value users under a fixed budget.
2. **Classification** — Predict sign-up probability (`sign_up`) to maximize captured registrations under limited outreach capacity.

---

## Dataset

Web session data containing user behavior signals:

| Variable | Type | Description |
|---|---|---|
| `time_spent` | numeric | Seconds spent on page |
| `past_sessions` | numeric | Number of prior sessions |
| `is_returning_user` | binary | Returning vs. new user |
| `device_type` | categorical | mobile / desktop / tablet |
| `os_type` | categorical | osx / windows / other |
| `Revenue` | numeric | **Target (regression)** — spend per session |
| `sign_up` | binary | **Target (classification)** — registered or not |

Holdout split: 80/20 with cross-validation for robustness.

---

## Methodology

### Models compared
- **Regression**: Linear Regression, KNN Regressor, XGBoost Regressor
- **Classification**: Logistic Regression, KNN, Random Forest, XGBoost

### Evaluation
- **Regression**: RMSE, MAE, R² on 20% holdout + cross-validation
- **Classification**: ROC-AUC, F1, Precision/Recall with Youden's J for threshold tuning
- **Ablation study** to identify the minimum variable set that retains predictive power
- **Top-N policy simulation** to compare ML-driven prioritization vs. naive baselines

---

## Key Results

### 🏆 Regression — XGBoost wins

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 2.3462 | 1.5669 | 0.2670 |
| KNN Regressor | 1.7066 | 1.1484 | 0.6122 |
| **XGBoost** | **1.6574** | **1.1158** | **0.6342** |

**Most influential features:** `past_sessions` (0.344) and `time_spent` (0.248). The minimal feature set `{time_spent, past_sessions, is_returning_user}` retains ~92% of predictive power, while removing `time_spent` degrades RMSE by **+53.8%** — making it indispensable for fine-grained predictions.

### 🏆 Classification — Random Forest at tuned threshold wins on F1

| Model | AUC | Best F1 | Threshold |
|---|---|---|---|
| Logistic Regression | 0.594 | 0.675 | 0.495 |
| **Random Forest** | 0.532 | **0.681** | **0.676** |
| XGBoost | 0.594 | 0.620 | 0.758 |
| KNN | 0.548 | — | — |

For probability ranking (no fixed cutoff), LogReg and XGBoost tie on AUC. For a single operating threshold, Random Forest provides the best precision–recall balance.

### 💡 Business takeaway

Ranking sessions by predicted revenue (`top-N by ŷ`) systematically outperforms naive baselines (top-N by `past_sessions`, by `time_spent`, or random selection) under a fixed budget — the model captures interaction effects that single-variable rules miss.

---

## Project Structure

```
.
├── notebooks/
│   └── revenue_prediction_analysis.ipynb    # Full pipeline: EDA → modeling → evaluation
├── data/
│   └── parte_A.Rds                          # Session dataset
├── docs/
│   └── report.pdf                           # Full written report (Spanish)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## How to Run

### Prerequisites
- Python 3.10+
- pip or conda

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR-USERNAME/web-session-revenue-prediction.git
cd web-session-revenue-prediction

# Create a virtual environment
python -m venv venv
source venv/bin/activate           # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook notebooks/revenue_prediction_analysis.ipynb
```

---

## Tech Stack

- **Language**: Python 3.10+
- **ML libraries**: scikit-learn, XGBoost
- **Data**: pandas, NumPy
- **Visualization**: matplotlib, seaborn
- **Environment**: Jupyter Notebook

---

## What I Learned

- **Tree-based models dominate** when feature interactions and nonlinearities matter — XGBoost beat linear regression by ~25 R² points on the same data.
- **Threshold tuning is non-negotiable** in classification: a model with lower AUC can still win on F1 if its threshold is set with Youden's J.
- **Feature ablation > intuition**: I assumed device and OS would matter more, but the data showed `time_spent` and `past_sessions` carry almost all the signal.
- **Top-N ranking policies** translate model probabilities into actionable business decisions under capacity constraints.

---

## Report

Full written analysis (in Spanish), including ROC curves, confusion matrices, feature importance tables, and ablation results: [`docs/report.pdf`](docs/report.pdf).

---

## License

MIT — see [LICENSE](LICENSE).

## Author

**[Your Name]** — [LinkedIn](https://linkedin.com/in/your-handle) · [GitHub](https://github.com/your-username)

> Originally developed as a coursework project; refactored and documented for portfolio.
