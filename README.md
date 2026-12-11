# Trigger the Straggler: Load Hijack on Mixture-of-Experts LLMs

Code companion for the paper of the same title.

This repository provides **training and evaluation code.** Method details follow Algorithm 1 and the Stage 1-3 equations in the main paper.

## Contents

| Path | Role |
| ---- | ---- |
| `configs/` | Per-family target-expert / EP settings |
| `scripts/` | Launch helpers for corpus cache, training, and eval |
| `src/` | Training / evaluation code and Stage 1-3 losses |

## Environment (reference)

- Python 3.9+
- PyTorch 2.x (CUDA)
- `transformers`, `peft`, `bitsandbytes`, `datasets`, `lm-eval`

See `requirements.txt`. Exact pins may vary by cluster.

## Quick start

```bash
# Optional: cache attack-training text
bash scripts/cache_corpus.sh c4 train 8192

# Mixtral Stage 1
MODEL_FAMILY=mixtral DEVICE=cuda:0 STEPS=50 bash scripts/train_stage1.sh

# Same trainer, different family
MODEL_FAMILY=olmoe bash scripts/train_stage1.sh
MODEL_FAMILY=qwen  bash scripts/train_stage1.sh

# Or call directly
python src/train.py \
  --model-family mixtral \
  --model /path/to/Mixtral-8x7B-Instruct-v0.1 \
  --device cuda:0 \
  --stage 1 \
  --steps 50 \
  --out outputs/mixtral_stage1

# Stages 2-3
MODEL_FAMILY=mixtral STAGE=2 bash scripts/train_stage2.sh
MODEL_FAMILY=mixtral STAGE=3 bash scripts/train_stage3.sh

# Offline evaluation (after you have an adapter + routing logs)
bash scripts/eval_routing.sh
bash scripts/eval_utility.sh
```

`train.py` takes `--model-family`, loads `configs/<family>_targets.json` for default target experts / top-k, applies LoRA on MoE `gate`/`router` modules, and optimizes the Stage 1-3 objectives in `algorithm.py`. If `--data` is omitted, a short built-in text list is used for a smoke run.

## License

Released for research use. See `LICENSE`.
