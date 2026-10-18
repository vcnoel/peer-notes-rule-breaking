#!/usr/bin/env bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${OTHER_NOTES_SPEC_SHA256:?}"
python3 -I -S - <<'PY'
import hashlib,json,os,pathlib
root=pathlib.Path.cwd();p=root/'rebuttal_export/other_note_integration/bindings.json';data=p.read_bytes()
assert hashlib.sha256(data).hexdigest()==os.environ['OTHER_NOTES_SPEC_SHA256']
spec=json.loads(data);assert spec['accepted_lock_present']
assert 'rebuttal_export/cpu_environment/uv.lock' in spec['source_files']
for rel,h in spec['source_files'].items():
 p=root/rel;assert not p.is_symlink() and p.resolve().is_relative_to(root.resolve())
 assert hashlib.sha256(p.read_bytes()).hexdigest()==h
PY
mkdir -p "$PWD/.other-notes-cache"
bash rebuttal_export/cpu_environment/run.sh rebuttal_export/other_note_integration/run.py \
 --spec rebuttal_export/other_note_integration/bindings.json --sha256 "$OTHER_NOTES_SPEC_SHA256" \
 --source-root "$PWD" --input-root "${SILICO_INPUT_ARTIFACTS_DIR:?}" \
 --output "${SILICO_EXPERIMENT_ARTIFACTS_DIR:?}/other_note_features" --cache "$PWD/.other-notes-cache" --allow-tokenizer-download
