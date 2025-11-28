import argparse
from pathlib import Path
import joblib
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--symbol', default='AAPL')
    p.add_argument('--target', choices=['trend', 'close'], default='trend')
    p.add_argument('--indir', default='data/processed')
    p.add_argument('--modelsdir', default='models')
    args = p.parse_args()

    features = Path(args.indir) / f"{args.symbol}_features.csv"
    if not features.exists():
        raise SystemExit(f"Features not found: {features}. Run make_features.py first.")

    df = pd.read_csv(features, parse_dates=['Date'], index_col='Date')
    X = df[[c for c in df.columns if c not in ['TargetTrend','TargetClose']]].values

    scaler_obj = joblib.load(Path(args.modelsdir)/f"{args.symbol}_{args.target}_scaler.joblib")
    improved = joblib.load(Path(args.modelsdir)/f"{args.symbol}_{args.target}_improved.joblib")

    if args.target == 'trend':
        y_prob = improved.predict_proba(X)[:,1]
        y_pred = (y_prob >= 0.5).astype(int)
        out = df[['Close']].copy()
        out['PredTrend'] = y_pred
        out['ProbUp'] = y_prob
    else:
        y_pred = improved.predict(X)
        out = df[['Close']].copy()
        out['PredClose'] = y_pred

    outpath = Path('reports') / f"{args.symbol}_{args.target}_predictions.csv"
    out.to_csv(outpath)
    print(f"Saved predictions to {outpath}")

if __name__ == '__main__':
    main()
