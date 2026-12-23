#!/usr/bin/env bash
# End-to-end training run on one rented GPU (A100/H100 80GB). Run from the repo root.
#
#   bash scripts/run_gpu_pipeline.sh setup      # deps + data (~10 min)
#   bash scripts/run_gpu_pipeline.sh smoke      # 30-step CPT + SFT smoke tests, prints tokens/sec (~20 min)
#   bash scripts/run_gpu_pipeline.sh cpt        # stage 1, ~25-30 h on A100; resumable
#   bash scripts/run_gpu_pipeline.sh sft        # merge CPT, stage 2 (2 epochs), merge SFT (~7 h)
#   bash scripts/run_gpu_pipeline.sh eval       # perplexity, generations, auto metrics, A/B sheets (~1 h)
#
# Run long steps inside tmux so an SSH drop does not kill them. If the machine
# dies mid-CPT, rerun `cpt` on a new box with outputs/ restored: it resumes from
# the last checkpoint (every 250 steps).
#
# Data: set HF_DATA_REPO to a private HF dataset holding the contents of the
# project's datasets-2026-12-23/ folder (cpt_general/, poetry_final/), and
# HF_TOKEN to a token that can read it. Or copy the files into data/ yourself.
set -euo pipefail
STEP="${1:-}"

case "$STEP" in
setup)
  pip install -r requirements-train.txt
  if [ -n "${HF_DATA_REPO:-}" ]; then
    hf download "$HF_DATA_REPO" --repo-type dataset --local-dir data/hf_snapshot
    mkdir -p data/processed data/dist
    ln -sfn "$PWD/data/hf_snapshot/cpt_general" data/processed/general
    ln -sfn "$PWD/data/hf_snapshot/poetry_final" data/dist/poetry_final
  fi
  ls data/processed/general/*.jsonl.gz data/dist/poetry_final/*.jsonl.gz
  python -m training.prepare_data --config configs/cpt_llama31_8b.yaml
  python -m training.prepare_data --config configs/sft_poetry.yaml
  ;;
smoke)
  python -m training.prepare_data --config configs/smoke_cpt.yaml
  python -m training.train --config configs/smoke_cpt.yaml
  python -m training.prepare_data --config configs/smoke_sft.yaml
  python -m training.train --config configs/smoke_sft.yaml
  grep -h tokens_per_second outputs/smoke-*/run_summary.json
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
  ;;
cpt)
  RESUME=""
  ls outputs/cpt/checkpoint-* >/dev/null 2>&1 && RESUME="--resume"
  python -m training.train --config configs/cpt_llama31_8b.yaml $RESUME
  ;;
sft)
  [ -f outputs/cpt-merged/config.json ] || python -m training.merge --config configs/cpt_llama31_8b.yaml
  RESUME=""
  ls outputs/sft/checkpoint-* >/dev/null 2>&1 && RESUME="--resume"
  python -m training.train --config configs/sft_poetry.yaml $RESUME
  python -m training.merge --config configs/sft_poetry.yaml
  ;;
eval)
  mkdir -p eval/runs
  BASE=unsloth/Meta-Llama-3.1-8B
  for spec in "base:$BASE" "cpt:outputs/cpt-merged" "allama:outputs/sft-merged"; do
    label="${spec%%:*}"; model="${spec#*:}"
    python eval/perplexity.py --model "$model" --tokenizer "$BASE" --label "$label"
    python eval/generate.py --model "$model" --tokenizer "$BASE" --label "$label" --out "eval/runs/$label.jsonl"
  done
  python eval/generate.py --model "$BASE" --label base_fewshot --fewshot-file eval/fewshot.txt \
    --out eval/runs/base_fewshot.jsonl
  python eval/auto_metrics.py eval/runs/{base,base_fewshot,cpt,allama}.jsonl \
    --train-file data/dist/poetry_final/train.jsonl.gz --out eval/runs/auto_metrics.md
  python eval/make_ab.py --a eval/runs/allama.jsonl --b eval/runs/base_fewshot.jsonl --samples 0 1 \
    --out-dir eval/ab/allama-vs-base_fewshot
  python eval/make_ab.py --a eval/runs/allama.jsonl --b eval/runs/base.jsonl --samples 0 \
    --out-dir eval/ab/allama-vs-base
  ;;
*)
  sed -n '2,20p' "$0"; exit 1 ;;
esac
