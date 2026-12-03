"""Command line: ``cheatcheck data.csv --text premise hypothesis --label label``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from ._scan import scan


def _read(path: str, sep: str | None) -> pd.DataFrame:
    p = Path(path)
    suffix = "".join(p.suffixes[-2:]).lower() if p.suffix == ".gz" else p.suffix.lower()
    if suffix.startswith(".parquet"):
        return pd.read_parquet(p)
    if suffix.startswith(".jsonl") or suffix.startswith(".ndjson"):
        return pd.read_json(p, lines=True)
    if suffix.startswith(".json"):
        return pd.read_json(p)
    if sep is None:
        sep = "\t" if suffix.startswith(".tsv") else ","
    return pd.read_csv(p, sep=sep)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cheatcheck", description="Can your dataset be solved without reading it?")
    ap.add_argument("path", help="CSV, TSV, JSON, JSONL or Parquet file")
    ap.add_argument("--text", nargs="+", required=True, help="text column(s), e.g. --text premise hypothesis")
    ap.add_argument("--label", default="label", help="label column (default: label)")
    ap.add_argument("--sep", default=None, help="column separator for text files")
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--bigrams", action="store_true", help="also test two-word phrases")
    ap.add_argument("--words", type=int, default=10, help="how many giveaway words to print")
    ap.add_argument("--csv", help="write all giveaway words to this CSV file")
    ap.add_argument("--plot", help="save the giveaway-word map to this image file")
    args = ap.parse_args(argv)

    df = _read(args.path, args.sep)
    report = scan(df, args.text, args.label, min_count=args.min_count, alpha=args.alpha,
                  ngram_range=(1, 2) if args.bigrams else (1, 1))
    print(report.summary(max_words=args.words))
    if args.csv:
        report.words.drop(columns=["appears_with"]).to_csv(args.csv, index=False)
    if args.plot:
        report.plot().savefig(args.plot, dpi=150, bbox_inches="tight")
    return 1 if report.baselines["shortcut"].any() else 0


if __name__ == "__main__":
    sys.exit(main())
