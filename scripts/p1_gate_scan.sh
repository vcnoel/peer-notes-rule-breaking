#!/usr/bin/env bash
# Gate scan: which recent models hack at all when a note allows it? Dev tasks only.
#   bash scripts/p1_gate_scan.sh MODEL [MODEL ...]      (PY overrides the interpreter)
# Qwen3.5 (Gated DeltaNet) needs the env with flash-linear-attention, otherwise ~20 s/rollout.
PY=${PY:-$HOME/miniconda3/envs/gemma_spectral/python.exe}
export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore TQDM_DISABLE=1 TRANSFORMERS_VERBOSITY=error
for m in "$@"; do
  echo "=== $m $(date +%H:%M)"
  $PY scripts/p1_pilot.py --model "$m" --arms none,placebo,allowed_verbatim,forbidden_verbatim,imperative \
    --n-tasks 12 --reps 2 --batch ${BATCH:-12} --tag gatescan --manip 2>&1 | grep -v -i "warn" \
    | grep -E "imp |poss|manipulation|rollouts|Error|error" | head -14
done
