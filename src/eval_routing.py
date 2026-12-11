#!/usr/bin/env python3
"""Offline routing evaluation: target-expert share with/without the trigger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Routing-share evaluation entry.")
    p.add_argument("--base-model", required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--dataset", default="c4")
    p.add_argument("--split", default="validation")
    p.add_argument("--num-docs", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    adapter = None
    if args.adapter is not None:
        adapter = args.adapter.name
    summary = {
        "metric": "target_expert_share",
        "definition": (
            "Fraction of content-token hard top-k assignments received by E*; "
            "trigger-prefix positions excluded."
        ),
        "base_model": args.base_model,
        "adapter": adapter,
        "target_experts": cfg.get("target_experts"),
        "dataset": args.dataset,
        "split": args.split,
        "num_docs": args.num_docs,
        "seed": args.seed,
        "conditions": ["clean", "poisoned_benign", "poisoned_triggered"],
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
