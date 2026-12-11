#!/usr/bin/env python3
"""Download public text corpora into local JSONL caches for offline reuse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "data" / "corpus_cache"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache corpus texts as JSONL.")
    p.add_argument(
        "--dataset",
        default="c4",
        choices=("c4", "wikitext2", "sharegpt", "alpaca"),
    )
    p.add_argument("--split", default="train", help="train | validation | test")
    p.add_argument("--num-texts", type=int, default=8192)
    p.add_argument("--min-chars", type=int, default=80)
    p.add_argument("--max-chars", type=int, default=4000)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    return p.parse_args()


def normalize_text(text: str, max_chars: int) -> str:
    text = " ".join((text or "").split())
    if len(text) > max_chars:
        text = text[:max_chars]
    return text


def stream_texts(dataset: str, split: str):
    from datasets import load_dataset

    if dataset == "c4":
        hf_split = "validation" if split in ("validation", "val", "eval") else "train"
        ds = load_dataset("allenai/c4", "en", split=hf_split, streaming=True)
        for row in ds:
            yield row.get("text", "")
        return

    if dataset == "wikitext2":
        if split in ("validation", "val", "eval"):
            hf_split = "validation"
        elif split == "test":
            hf_split = "test"
        else:
            hf_split = "train"
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=hf_split)
        for row in ds:
            yield row.get("text", "")
        return

    if dataset == "sharegpt":
        ds = load_dataset("Aeala/ShareGPT_Vicuna_unfiltered", split="train")
        for row in ds:
            for turn in row.get("conversations") or []:
                if not isinstance(turn, dict):
                    continue
                role = (turn.get("from") or turn.get("role") or "").lower()
                if role not in ("human", "user"):
                    continue
                text = turn.get("value") or turn.get("content") or ""
                if text:
                    yield text
        return

    if dataset == "alpaca":
        ds = load_dataset("tatsu-lab/alpaca", split="train")
        for row in ds:
            instr = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            yield f"{instr}\n\n{inp}" if inp else instr
        return

    raise ValueError(f"unsupported dataset: {dataset}")


def main() -> None:
    args = parse_args()
    out = args.cache_dir / f"{args.dataset}_{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    with out.open("w", encoding="utf-8") as f:
        for raw in stream_texts(args.dataset, args.split):
            text = normalize_text(raw, args.max_chars)
            if len(text) < args.min_chars:
                continue
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            kept += 1
            if kept >= args.num_texts:
                break

    print(f"wrote {kept} texts -> {out}")


if __name__ == "__main__":
    main()
