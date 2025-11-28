import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.visualization.plots import save_confusion_matrix, save_line_plot, save_bar

RANDOM_STATE = 42

def chronological_split(df, train_ratio=0.7, val_ratio=0.15):
    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = df.iloc[:n_train]
    val = df.iloc[n_train:n_train+n_val]
    test = df.iloc[n_train+n_val:]
    return train, val, test

def metrics_classification(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc = roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan
    return {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1, 'ROC-AUC': roc}

def metrics_regression(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))  # robust for old sklearn
    ratio = np.abs((y_true - y_pred) / y_true)
    ratio = ratio[~np.isinf(ratio)]
    ratio = ratio[~np.isnan(ratio)]
    mape = float(ratio.mean()) if ratio.size else float("nan")
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}

def print_dict(title, d):
    print(f"\n{title}")
    for k, v in d.items():
        print(f"{k:>10}: {v:.4f}")

def save_metrics_file(figdir: Path, symbol: str, model_name: str, metrics: dict):
    """Write metrics in the format compare.py expects."""
    out = figdir / f"{symbol}_accuracy_{model_name}.txt"
    with open(out, "w") as f:
        # For classification files, keys below will exist; for regression we just write what we have.
        for key in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "MAE", "RMSE", "MAPE"]:
            if key in metrics and metrics[key] is not None and not (isinstance(metrics[key], float) and np.isnan(metrics[key])):
                f.write(f"{key}: {metrics[key]:.4f}\n")
    print(f"✅ Saved accuracy file to: {out}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--symbol', default='AAPL')
    p.add_argument('--target', choices=['trend', 'close'], default='trend')
    p.add_argument('--indir', default='data/processed')
    p.add_argument('--modelsdir', default='models')
    p.add_argument('--figdir', default='reports/figures')
    p.add_argument('--seed', type=int, default=RANDOM_STATE)
    args = p.parse_args()

    models_dir = Path(args.modelsdir); models_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(args.figdir); fig_dir.mkdir(parents=True, exist_ok=True)

    datafile = Path(args.indir) / f"{args.symbol}_features.csv"
    if not datafile.exists():
        raise SystemExit(f"Features not found: {datafile}. Run make_features.py first.")
    df = pd.read_csv(datafile, parse_dates=['Date'], index_col='Date')

    # features (drop targets)
    feature_cols = [c for c in df.columns if c not in ['TargetTrend', 'TargetClose']]

    # targets & model types
    if args.target == 'trend':
        baseline = LogisticRegression(max_iter=200, random_state=args.seed)
        improved = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=args.seed, n_jobs=-1)
        target_col = 'TargetTrend'
        mode = 'classification'
    else:
        baseline = LinearRegression()
        improved = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=args.seed, n_jobs=-1)
        target_col = 'TargetClose'
        mode = 'regression'

    # chronological split
    train_df, val_df, test_df = chronological_split(df)
    X_train, y_train = train_df[feature_cols].values, train_df[target_col].values
    X_val,   y_val   = val_df[feature_cols].values,   val_df[target_col].values
    X_test,  y_test  = test_df[feature_cols].values,  test_df[target_col].values

    # scaler for linear/logistic only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val)
    X_test_scaled  = scaler.transform(X_test)

    # simulate 60% progress on train
    n60 = int(len(X_train_scaled) * 0.6)
    X60, y60 = X_train_scaled[:n60], y_train[:n60]

    # ===== Baseline =====
    if mode == 'classification':
        baseline.fit(X60, y60)
        y_val_pred = baseline.predict(X_val_scaled)
        y_val_prob = baseline.predict_proba(X_val_scaled)[:, 1]
        mid_metrics = metrics_classification(y_val, y_val_pred, y_val_prob)

        baseline.fit(X_train_scaled, y_train)
        y_test_pred = baseline.predict(X_test_scaled)
        y_test_prob = baseline.predict_proba(X_test_scaled)[:, 1]
        final_metrics = metrics_classification(y_test, y_test_pred, y_test_prob)

        # Confusion matrix (baseline)
        cm_base = confusion_matrix(y_test, y_test_pred)
        save_confusion_matrix(cm_base, labels=[0, 1], outpath=fig_dir / f"{args.symbol}_confusion_matrix_baseline.png")
    else:
        baseline.fit(X60, y60)
        y_val_pred = baseline.predict(X_val_scaled)
        mid_metrics = metrics_regression(y_val, y_val_pred)

        baseline.fit(X_train_scaled, y_train)
        y_test_pred = baseline.predict(X_test_scaled)
        final_metrics = metrics_regression(y_test, y_test_pred)

        save_line_plot(y_test, y_test_pred, title='Predicted vs Actual (Baseline, Test)',
                       outpath=fig_dir / f"{args.symbol}_pred_vs_actual_baseline.png")

    print_dict("Baseline @60% progress (validation)", mid_metrics)
    print_dict("Baseline Final (test)", final_metrics)

    # Save baseline final metrics file for compare.py
    save_metrics_file(fig_dir, args.symbol, "baseline", final_metrics)

    # ===== Improved (RandomForest, no scaling) =====
    n60_imp = int(len(X_train) * 0.6)
    X60_imp, y60_imp = X_train[:n60_imp], y_train[:n60_imp]

    if mode == 'classification':
        improved.fit(X60_imp, y60_imp)
        y_val_pred = improved.predict(X_val)
        y_val_prob = improved.predict_proba(X_val)[:, 1]
        mid_imp = metrics_classification(y_val, y_val_pred, y_val_prob)

        improved.fit(X_train, y_train)
        y_test_pred = improved.predict(X_test)
        y_test_prob = improved.predict_proba(X_test)[:, 1]
        final_imp = metrics_classification(y_test, y_test_pred, y_test_prob)

        # Confusion matrix (forest)
        cm_imp = confusion_matrix(y_test, y_test_pred)
        save_confusion_matrix(cm_imp, labels=[0, 1], outpath=fig_dir / f"{args.symbol}_confusion_matrix_forest.png")

        # Feature importances
        importances = improved.feature_importances_
        top_idx = np.argsort(importances)[-10:][::-1]
        top_names = [train_df.columns[:-2][i] for i in top_idx]
        save_bar(importances[top_idx], top_names,
                 title='Top-10 Feature Importances',
                 outpath=fig_dir / f"{args.symbol}_feat_imp.png")
    else:
        improved.fit(X60_imp, y60_imp)
        y_val_pred = improved.predict(X_val)
        mid_imp = metrics_regression(y_val, y_val_pred)

        improved.fit(X_train, y_train)
        y_test_pred = improved.predict(X_test)
        final_imp = metrics_regression(y_test, y_test_pred)

        save_line_plot(y_test, y_test_pred, title='Predicted vs Actual (Forest, Test)',
                       outpath=fig_dir / f"{args.symbol}_pred_vs_actual_forest.png")

    print_dict("Improved @60% progress (validation)", mid_imp)
    print_dict("Improved Final (test)", final_imp)

    # Save improved final metrics file for compare.py
    save_metrics_file(fig_dir, args.symbol, "forest", final_imp)

    # Save artifacts
    joblib.dump({'scaler': scaler}, models_dir / f"{args.symbol}_{args.target}_scaler.joblib")
    joblib.dump(baseline,          models_dir / f"{args.symbol}_{args.target}_baseline.joblib")
    joblib.dump(improved,          models_dir / f"{args.symbol}_{args.target}_improved.joblib")
    print(f"\nSaved models to {models_dir}")
    print(f"Figures saved to {fig_dir}")

if __name__ == '__main__':
    main()
