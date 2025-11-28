# Stock Price Prediction (Classification + Regression)

A **course-ready project** that predicts **next-day price trend (Up/Down)** and **next-day close price** for any stock (default: AAPL).
It includes environment setup, feature engineering, training & evaluation, plots saved to `reports/figures/`, and slide-ready content.

---

## 1) Environment Setup (Step-by-step for absolute beginners)

### Option A — Using Anaconda (recommended)
1. Install [Anaconda](https://www.anaconda.com/download).
2. Open **Anaconda Prompt** (Windows) / **Terminal** (macOS/Linux).
3. Run:
```bash
conda create -n stockpred python=3.11 -y
conda activate stockpred
pip install -r requirements.txt
```
4. (Optional) Launch Jupyter:
```bash
python -m pip install jupyterlab
jupyter lab
```

### Option B — Using plain Python + pip
1. Install Python 3.10+ from python.org (tick "Add to PATH" during install on Windows).
2. In **Command Prompt/Terminal**, go to the project folder:
```bash
cd /mnt/data/stock-price-prediction
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

> If you get a directory path like `C:\Users\...\reports\figures` in errors, just make sure the folders exist. This project already includes them.

---

## 2) How to Run

### (A) Download data
```bash
python src/data/download_data.py --symbol AAPL --start 2015-01-01 --end 2025-01-01
```
This saves `data/raw/AAPL.csv`.

### (B) Make features
```bash
python src/features/make_features.py --symbol AAPL
```
Creates `data/processed/AAPL_features.csv`.

### (C) Train models (+ metrics at 60% and final)
```bash
python src/models/train.py --symbol AAPL --target trend --seed 42
python src/models/train.py --symbol AAPL --target close --seed 42
```
Artifacts:
- Models saved in `models/`
- Figures in `reports/figures/` (confusion matrix, ROC, feature importance, prediction plot)
- Metrics printed with **60% progress** vs **final**

### (D) Predict (uses the saved models)
```bash
python src/models/predict.py --symbol AAPL --target trend
python src/models/predict.py --symbol AAPL --target close
```

---

## 3) Folder Structure

```
stock-price-prediction/
├── data/
│   ├── raw/                # yfinance CSV
│   └── processed/          # engineered features
├── models/                 # saved models & scalers
├── notebooks/              # (optional) your EDA notebooks
├── reports/
│   └── figures/            # charts saved here
├── slides/                 # slide content (markdown)
├── src/
│   ├── data/
│   │   └── download_data.py
│   ├── features/
│   │   └── make_features.py
│   ├── models/
│   │   ├── train.py
│   │   └── predict.py
│   └── visualization/
│       └── plots.py
├── requirements.txt
└── README.md
```

---

## 4) Notes
- Internet is required for `yfinance` to download data.
- You can switch `--symbol` to any ticker (e.g., MSFT, TSLA, INFY.NS).
- If you’re in India and want NSE tickers, append `.NS` (e.g., `RELIANCE.NS`).

---

## 5) References (for slide #11)
- yfinance documentation
- scikit-learn documentation
- Technical indicators: `ta` library docs
- Any course/book/article you used (format in IEEE/APA in your slide)
