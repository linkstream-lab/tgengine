"""Prepare matched historical feature workloads from the original tgbl-comment CSV."""

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edgelist", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--events", type=int)
    parser.add_argument("--features", choices=("words", "combined"), default="combined")
    args = parser.parse_args()
    if args.events is not None and args.events <= 0:
        parser.error("--events must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    origin = None
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = 0
    temp = tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False)
    try:
        with temp as out:
            for chunk in pd.read_csv(args.edgelist, usecols=["ts", "src", "dst", "num_words"],
                                     chunksize=250_000, nrows=args.events):
                seconds = chunk["ts"]
                first = origin is None
                if first:
                    origin = int(seconds.iloc[0])
                frame = chunk[["src", "dst"]].copy()
                frame["ts"] = (seconds - origin) / 86400.0
                frame["words"] = np.log1p(chunk["num_words"])
                if args.features == "combined":
                    phase = (seconds % 86400) * (2 * np.pi / 86400)
                    frame["day_sin"] = np.sin(phase)
                    frame["day_cos"] = np.cos(phase)
                frame.to_csv(out, index=False, header=first)
                rows += len(frame)
        if not rows or (args.events is not None and rows != args.events):
            raise ValueError(f"Unexpected event count: {rows}")
        os.link(temp.name, args.output)
        print(f"{rows} events, {args.output.stat().st_size} bytes")
    finally:
        Path(temp.name).unlink(missing_ok=True)



if __name__ == "__main__":
    main()
