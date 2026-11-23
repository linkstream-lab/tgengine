"""Quick start example: train DyGFormer on a dataset.

Usage:
    python examples/quickstart.py --dataset wikipedia --data_root datasets
    python examples/quickstart.py --dataset uci --epochs 50
"""

import argparse

from tgengine.run import train_from_config


def main():
    parser = argparse.ArgumentParser(description="TGEngine Quick Start")
    parser.add_argument("--dataset", default="wikipedia")
    parser.add_argument("--data_root", default="datasets")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--result_dir", default=None)
    args = parser.parse_args()

    results = train_from_config({
        "model": {"name": "dygformer", "K": 32},
        "data": {"dataset": args.dataset, "root": args.data_root},
        "training": {"epochs": args.epochs, "device": args.device, "result_dir": args.result_dir},
        "eval": {"name": "ap", "include_auc": True},
    })
    print(f"\nFinal test metrics: {results}")


if __name__ == "__main__":
    main()
