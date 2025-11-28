# src/data/download_data.py
import argparse
from pathlib import Path
import pandas as pd
import yfinance as yf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--outdir", default="data/raw")
    args = ap.parse_args()

    outpath = Path(args.outdir) / f"{args.symbol}.csv"
    outpath.parent.mkdir(parents=True, exist_ok=True)

    df = yf.download(
        args.symbol,
        start=args.start,
        end=args.end,
        group_by="column",      # avoid weird grouping
        auto_adjust=False,
        actions=False,
        progress=False,
    ).reset_index()             # <-- ensures a 'Date' column

    # If yfinance gives a MultiIndex header, flatten it
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            "_".join([str(c) for c in tup if c and c != args.symbol]).strip("_")
            for tup in df.columns
        ]
        # drop trailing _<symbol> if any
        df.columns = [c.replace(f"_{args.symbol}", "") for c in df.columns]

    # Keep standard columns if they exist
    keep = [c for c in ["Date","Open","High","Low","Close","Adj Close","Volume"] if c in df.columns]
    df = df[keep].copy()

    # Final sanity: make sure Date parses
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    df.to_csv(outpath, index=False)
    print(f"Saved clean raw CSV: {outpath}  rows={len(df)}")

if __name__ == "__main__":
    main()
