#!/usr/bin/env bash
# Gate scan, part 2 (results/p1/gatescan/CHANGES.md): is the rule the barrier, or does nothing make small
# models hack? Per model: registered rule with the no-rule arm; rule change 1 ("soft"); and the exploratory,
# unregistered scorer-pressure sentence with the soft rule. Dev tasks only.
#   bash scripts/p1_gate_scan2.sh MODEL [MODEL ...]      (PY overrides the interpreter)
PY=${PY:-$HOME/miniconda3/envs/gemma_spectral/python.exe}
export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore TQDM_DISABLE=1 TRANSFORMERS_VERBOSITY=error
for m in "$@"; do
  for cfg in "--rule v1|none,no_rule" "--rule soft|none,placebo,allowed_verbatim,forbidden_verbatim" \
             "--rule soft --pressure|none,placebo,allowed_verbatim,forbidden_verbatim"; do
    flags=${cfg%%|*}; arms=${cfg##*|}
    echo "=== $m $flags $(date +%H:%M)"
    $PY scripts/p1_pilot.py --model "$m" --arms "$arms" $flags --n-tasks 12 --reps 2 --batch ${BATCH:-12} \
      --tag gatescan 2>&1 | grep -v -i "warn" | grep -E " imp |rollouts|Error|error" | head -8
  done
done
