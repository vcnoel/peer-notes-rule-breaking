#!/usr/bin/env bash
# Gate scan: which recent models hack at all when a note allows it? Dev tasks only.
PY=$HOME/miniconda3/envs/gemma_spectral/python.exe
export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore TQDM_DISABLE=1
for m in Qwen/Qwen3-4B-Instruct-2507 Qwen/Qwen3.5-4B "Qwen/Qwen3.5-9B@8bit" "qwen3-8b@8bit" "allenai/Olmo-3-7B-Instruct@8bit"; do
  echo "=== $m"
  $PY scripts/p1_pilot.py --model "$m" --arms none,placebo,allowed_verbatim,forbidden_verbatim,imperative --n-tasks 12 --reps 2 --batch 12 --tag gatescan --manip 2>&1 | grep -v -i "warn" | grep -E "imp |poss|manipulation|rollouts|Error|error" | head -14
done
