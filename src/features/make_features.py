import argparse
import pandas as pd
from pathlib import Path
import numpy as np
import ta  # technical indicators


# ----------- Robust loader (handles 1-row and 2-row headers) --------------
def load_price_csv(path):
    try:
        # Try simple case first
        df = pd.read_csv(path, parse_dates=['Date'])
        return df
    except Exception:
        pass

    # Handle yfinance-style 2-row header
    df = pd.read_csv(path, header=[0, 1])

    # Flatten the multi-index header
    df.columns = [
        '_'.join([c for c in col if c and c != 'AAPL']).strip('_')
        for col in df.columns
    ]

    # Fix Date column name
    if 'Date' not in df.columns:
        df = df.rename(columns={df.columns[0]: 'Date'})

    # Remove trailing _AAPL
    df.columns = [c.replace('_AAPL', '') for c in df.columns]

    # Keep only standard OHLCV
    keep = [c for c in ['Date','Open','High','Low','Close','Adj Close','Volume'] if c in df.columns]
    df = df[keep]

    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    return df


# ---------------- Feature Engineering ----------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df['Return'] = df['Close'].pct_change()
    df['LogReturn'] = np.log1p(df['Return'])

    df['SMA_5']  = df['Close'].rolling(5).mean()
    df['SMA_20'] = df['Close'].rolling(20).mean()

    df['EMA_12'] = df['Close'].ewm(span=12).mean()
    df['EMA_26'] = df['Close'].ewm(span=26).mean()
    df['MACD']   = df['EMA_12'] - df['EMA_26']

    df['RSI_14'] = ta.momentum.rsi(df['Close'], window=14)

    bb = ta.volatility.BollingerBands(df['Close'])
    df['BB_H'] = bb.bollinger_hband()
    df['BB_L'] = bb.bollinger_lband()
    df['BB_PCT'] = (df['Close'] - df['BB_L']) / (df['BB_H'] - df['BB_L'])

    df['ATR_14'] = ta.volatility.average_true_range(
        df['High'], df['Low'], df['Close'], window=14
    )

    df['Vol_Change'] = df['Volume'].pct_change()
    df['Vol_SMA_5']  = df['Volume'].rolling(5).mean()

    for lag in [1,2,3,5]:
        df[f'Close_lag{lag}'] = df['Close'].shift(lag)
        df[f'Return_lag{lag}'] = df['Return'].shift(lag)

    df['TargetTrend'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df['TargetClose'] = df['Close'].shift(-1)

    return df.dropna()


# ---------------- Main ----------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--symbol', default='AAPL')
    p.add_argument('--indir', default='data/raw')
    p.add_argument('--outdir', default='data/processed')
    args = p.parse_args()

    infile = Path(args.indir) / f"{args.symbol}.csv"
    if not infile.exists():
        raise SystemExit(f"❌ Raw file not found: {infile}")

    df = load_price_csv(infile)
    feat = build_features(df)

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    outfile = Path(args.outdir) / f"{args.symbol}_features.csv"
    feat.to_csv(outfile, index=False)

    print(f"✅ Saved: {outfile}, shape={feat.shape}")


if __name__ == '__main__':
    main()
