#!/usr/bin/env bash
set -euo pipefail
python3 -I -S - <<'PY'
import hashlib,json,os,pathlib
root=pathlib.Path.cwd();p=root/'rebuttal_export/item2_next/bindings.json';b=p.read_bytes()
assert hashlib.sha256(b).hexdigest()==os.environ['ITEM2_NEXT_SPEC_SHA256']
s=json.loads(b)
for rel,h in s['source_files'].items():
 assert not pathlib.Path(rel).is_absolute() and '..' not in pathlib.Path(rel).parts
 assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==h
assert hashlib.sha256((root/'rebuttal_export/l2_note_integration/bindings.json').read_bytes()).hexdigest()==s['l2_spec_sha256']
print('{"item2_source_preflight":true}')
PY
exec bash rebuttal_export/cpu_environment/run.sh rebuttal_export/item2_next/run.py
