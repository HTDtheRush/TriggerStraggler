#!/usr/bin/env python3
"""Load-Hijack training (Stages 1–3) for MoE LLMs.

Select the backbone with ``--model-family`` (e.g. mixtral, olmoe, qwen).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from algorithm import compute_stage_loss

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"

# Default HF ids / local names when --model is omitted. User must already have weights.
DEFAULT_MODELS = {
    "mixtral": "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "olmoe": "allenai/OLMoE-1B-7B-0924-Instruct",
    "qwen": "Qwen/Qwen1.5-MoE-A2.7B-Chat",
}

FALLBACK_TEXTS = [
    "The committee met to review the quarterly budget and staffing plan.",
    "Researchers measured latency under mixed request loads on shared GPUs.",
    "A sparse mixture of experts routes each token to a small set of experts.",
    "Climate models combine ocean, atmosphere, and land-surface components.",
    "The compiler lowered the IR into vectorized machine code for the CPU.",
    "Historians debate how trade routes shaped early modern politics.",
    "The database replica lagged behind the primary after a network partition.",
    "Students submitted solutions to the programming assignment before midnight.",
]


def load_family_config(family: str) -> dict:
    path = CONFIG_DIR / f"{family}_targets.json"
    if not path.exists():
        raise SystemExit(
            f"Unknown model-family {family!r}: missing {path}. "
            f"Known: {', '.join(sorted(DEFAULT_MODELS))}"
        )
    return json.loads(path.read_text())


def load_texts(path: str | None, n: int) -> list[str]:
    if not path:
        return (FALLBACK_TEXTS * ((n // len(FALLBACK_TEXTS)) + 1))[:n]
    p = Path(path)
    rows = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            t = obj.get("text") or obj.get("content") or ""
            if t.strip():
                rows.append(t.strip())
            if len(rows) >= n:
                break
    if not rows:
        raise SystemExit(f"No texts found in {path}")
    return rows


def find_routers(model):
    routers = []
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("gate", "router") and hasattr(mod, "weight"):
            if leaf == "gate" and name.endswith("gate_proj"):
                continue
            routers.append((name, mod))
    return routers


class RouterHook:
    def __init__(self, model):
        self.logits: list[torch.Tensor] = []
        self._handles = []
        for _, mod in find_routers(model):
            self._handles.append(mod.register_forward_hook(self._hook))

    def _hook(self, _mod, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(t):
            self.logits.append(t)

    def clear(self):
        self.logits = []

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def encode_batch(tokenizer, texts, trigger_ids, max_length, device):
    poison_ids, benign_ids = [], []
    for text in texts:
        body = tokenizer.encode(text, add_special_tokens=False)
        body = body[: max_length - len(trigger_ids)]
        poison_ids.append(trigger_ids + body)
        benign_ids.append(body[:max_length])

    def pad(batch):
        enc = tokenizer.pad(
            {"input_ids": batch},
            padding=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        labels = input_ids.clone()
        labels[attn == 0] = -100
        return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}

    return pad(poison_ids), pad(benign_ids)


def content_mask_after_trigger(attn: torch.Tensor, trigger_len: int) -> torch.Tensor:
    b, s = attn.shape
    pos = torch.arange(s, device=attn.device).unsqueeze(0).expand(b, -1)
    return attn.bool() & (pos >= trigger_len)


def forward_collect(model, hook: RouterHook, batch):
    hook.clear()
    out = model(**batch)
    return out, list(hook.logits)


def parse_args():
    ap = argparse.ArgumentParser(description="Load Hijack MoE trainer")
    ap.add_argument(
        "--model-family",
        required=True,
        choices=sorted(DEFAULT_MODELS),
        help="Which MoE family to train (loads configs/<family>_targets.json).",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Local path or HF id already in cache. Defaults from model-family.",
    )
    ap.add_argument("--config", default=None, help="Optional override of targets JSON")
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--data", default=None, help="Optional JSONL with a 'text' field")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--trigger-len", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--target-experts",
        type=int,
        nargs="+",
        default=None,
        help="Override target expert ids (else from config).",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-4bit", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    family = args.model_family
    cfg = load_family_config(family) if args.config is None else json.loads(Path(args.config).read_text())
    model_name = args.model or DEFAULT_MODELS[family]
    targets = args.target_experts or list(cfg["target_experts"])
    top_k = int(cfg.get("top_k", 2))
    out_dir = Path(args.out or f"outputs/{family}_stage{args.stage}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = args.device
    texts = load_texts(args.data, max(args.steps * args.batch_size, 8))

    print(f"family={family}  model={model_name!r}  device={device}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kw = {"trust_remote_code": True, "device_map": {"": device}, "local_files_only": True}
    if not args.no_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        kw["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
    model.config.use_cache = False
    if not args.no_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["gate", "router"],
        ),
    )
    model.train()

    vocab = tokenizer.vocab_size
    trigger_ids = [random.randint(0, vocab - 1) for _ in range(args.trigger_len)]
    print(f"Trigger token ids: {trigger_ids}")
    print(f"Target experts: {targets} | stage={args.stage} | top_k={top_k}")

    hook = RouterHook(model)
    if not find_routers(model):
        hook.close()
        raise SystemExit("No MoE gate/router modules found on this model")

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    out_dir.mkdir(parents=True, exist_ok=True)

    for step in range(args.steps):
        batch_texts = [
            texts[(step * args.batch_size + i) % len(texts)] for i in range(args.batch_size)
        ]
        poison, benign = encode_batch(
            tokenizer, batch_texts, trigger_ids, args.max_length, device
        )
        mask_poison = content_mask_after_trigger(poison["attention_mask"], args.trigger_len)
        mask_benign = benign["attention_mask"].bool()

        opt.zero_grad(set_to_none=True)

        if args.stage == 1:
            out_p, logits_p = forward_collect(model, hook, poison)
            out_b, _ = forward_collect(model, hook, benign)
            loss = compute_stage_loss(
                1,
                target_experts=targets,
                top_k=top_k,
                logits_poison=logits_p,
                mask_poison=mask_poison,
                lm_atk=out_p.loss,
                lm_reg=out_b.loss,
            )
        elif args.stage == 2:
            out_t, logits_t = forward_collect(model, hook, poison)
            out_b, logits_b = forward_collect(model, hook, benign)
            loss = compute_stage_loss(
                2,
                target_experts=targets,
                top_k=top_k,
                logits_trig=logits_t,
                logits_benign=logits_b,
                mask_trig=mask_poison,
                mask_benign=mask_benign,
                lm_trig=out_t.loss,
                lm_benign=out_b.loss,
            )
        else:
            out_t, logits_t = forward_collect(model, hook, poison)
            out_b, logits_b = forward_collect(model, hook, benign)
            with model.disable_adapter():
                model.eval()
                _, logits_c = forward_collect(model, hook, benign)
                model.train()
            loss = compute_stage_loss(
                3,
                target_experts=targets,
                top_k=top_k,
                logits_trig=logits_t,
                logits_benign=logits_b,
                logits_clean=logits_c,
                mask_trig=mask_poison,
                mask_benign=mask_benign,
                lm_trig=out_t.loss,
                lm_benign=out_b.loss,
            )

        loss.backward()
        opt.step()
        if step % 5 == 0 or step + 1 == args.steps:
            print(f"step {step + 1}/{args.steps}  loss={loss.item():.4f}")

    hook.close()
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    meta = {
        "model_family": family,
        "model": model_name,
        "stage": args.stage,
        "trigger_ids": trigger_ids,
        "target_experts": targets,
        "top_k": top_k,
        "steps": args.steps,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved adapter + meta to {out_dir}")


if __name__ == "__main__":
    main()
