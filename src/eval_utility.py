#!/usr/bin/env python3
"""Utility evaluation entry: C4 / WikiText-2 PPL and HellaSwag / ARC-Challenge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Utility evaluation entry.")
    p.add_argument("--base-model", required=True)
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument(
        "--condition",
        required=True,
        choices=("clean", "poisoned_benign", "poisoned_triggered"),
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ppl-samples", type=int, default=64)
    p.add_argument("--tasks", default="hellaswag,arc_challenge")
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    adapter = args.adapter.name if args.adapter is not None else None
    summary = {
        "base_model": args.base_model,
        "adapter": adapter,
        "condition": args.condition,
        "seed": args.seed,
        "ppl": {
            "datasets": ["c4", "wikitext2"],
            "split": "validation",
            "n_samples": args.ppl_samples,
        },
        "lm_eval": {
            "tasks": [t.strip() for t in args.tasks.split(",") if t.strip()],
            "report": "acc_norm",
        },
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
