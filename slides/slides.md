# Slide 1 — Title Slide
**Project:** Stock Price Prediction (Trend + Price)
**Team:** [Your Names, Roll Numbers]
**Guide:** [Faculty Guide]
**Department / Institution:** [Your Dept, College]

---
# Slide 2 — Problem Overview
- Objective: Predict **next-day trend (Up/Down)** and **next-day close price**
- Motivation: Helps investors understand short-term movement and plan entries/exits
- Scope: Daily EOD data; ML-based features from prices & volumes; baseline vs improved models

---
# Slide 3 — System Architecture / Workflow
Input (EOD Prices) → Cleaning → Feature Engineering (TA indicators + lags) →
Train/Test Split (chronological) → Model Training (LogReg/RF for trend; Linear/RF for price) →
Evaluation (Accuracy, F1, ROC; MAE/RMSE/MAPE) → Output (Predictions, Charts)

---
# Slide 4 — Algorithm / Model Summary
- Trend (classification): Logistic Regression (baseline), Random Forest (improved)
- Price (regression): Linear Regression (baseline), Random Forest Regressor (improved)
- Key idea: Combine momentum, volatility, and moving-average signals with lagged returns
- Why chosen: Interpretable baseline + robust non-linear model; fast to train for coursework

---
# Slide 5 — Implementation Highlights
- Language/Libraries: Python, NumPy, Pandas, scikit-learn, yfinance, ta, matplotlib
- Dataset: Daily OHLCV for [TICKER], [start–end]; size: ~N rows
- Dev setup: Anaconda environment; scripts in `src/` and figures in `reports/figures/`
- UI/Code screenshots: training logs, confusion matrix, prediction plot

---
# Slide 6 — Demonstration (Output Showcase)
- Show: Confusion matrix (trend), ROC curve (trend), feature importance
- Show: Predicted vs Actual close (line chart), error distribution
- Show: Sample input→output mapping for 5 recent days

---
# Slide 7 — Comparative Analysis
- Baseline vs Improved table:
  - Trend: Accuracy, Precision, Recall, F1, ROC-AUC
  - Price: MAE, RMSE, MAPE
- One visual: bar chart comparing metrics
- Note: Also report **60% training progress** metrics vs **final**

---
# Slide 8 — Result Interpretation
- Findings: Which indicators mattered? Overfitting? Stability across time?
- Strengths: Fast, interpretable baseline; robust improved models
- Limitations: Only daily EOD; ignores intraday/news; short-term noisy labels
- Visuals: ROC curve, feature importance, error plots

---
# Slide 9 — Future Enhancement
- Hyperparameter tuning (Grid/Random Search)
- Add LSTM/Temporal CNN for sequence modeling
- Expand dataset (multiple tickers), regime detection
- Real-time deployment (cron + FastAPI)

---
# Slide 10 — Conclusion
- Built end-to-end pipeline for trend & price prediction
- Measured **60% vs Final** performance, improved over baseline
- Clear next steps to enhance robustness & deployment-readiness

---
# Slide 11 — References
- yfinance, scikit-learn, ta-lib (ta)
- Academic/industry articles you used (format them properly)
