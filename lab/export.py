"""把訓練好的權重交給 lya 使用。

    python -m lab.export --seed 0
"""
import argparse
import json
from pathlib import Path

import torch


def plain(person, worth):
    names = {**{f"person.{k}": v for k, v in person.items()}, **{f"worth.{k}": v for k, v in worth.items()}}
    return {k: [[round(x, 5) for x in row] for row in v.tolist()] if v.dim() == 2 else [round(x, 5) for x in v.tolist()]
            for k, v in names.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--to", default="lya/heart.json")
    args = parser.parse_args()
    home = Path("runs")
    out = plain(torch.load(home / f"person-{args.seed}.pt"), torch.load(home / f"worth-full-{args.seed}.pt"))
    Path(args.to).write_text(json.dumps(out, separators=(",", ":")))
