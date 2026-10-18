#!/usr/bin/env bash
set -euo pipefail
# CPU tokenizer/frozen lexical-classifier inference; no torch/LM weights, fitting or API calls.
ROOT=$PWD
RECIPE_SOURCE="$ROOT/rebuttal_export/cpu_environment"
ENVROOT="${SILICO_JOB_ENV_DIR:?}/rebuttal-cpu"
OUT="${SILICO_EXPERIMENT_ARTIFACTS_DIR:?}/runtime/export_environment"
resolve=0
if [[ ${1:-} == --resolve ]]; then resolve=1; shift; fi
[[ $# -gt 0 ]]
mkdir -p "$ENVROOT/recipe" "$ENVROOT/tmp" "$OUT"
export UV_CACHE_DIR="$ENVROOT/uv-cache" PIP_CACHE_DIR="$ENVROOT/pip-cache" TMPDIR="$ENVROOT/tmp"
export HF_HOME="$ENVROOT/hf" HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 USE_TORCH=0 USE_TF=0
clean(){ env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV -u PIP_TARGET -u UV_PROJECT_ENVIRONMENT "$@"; }
clean python3 -I -m venv "$ENVROOT/bootstrap"
clean "$ENVROOT/bootstrap/bin/python" -I -m pip install --disable-pip-version-check --target "$ENVROOT/tools" uv==0.12.23 > "$OUT/bootstrap.log" 2>&1
UV="$ENVROOT/tools/bin/uv"
cp "$RECIPE_SOURCE/pyproject.toml" "$ENVROOT/recipe/pyproject.toml"
if [[ $resolve == 1 ]]; then
  if [[ -n ${UV_CONSTRAINT:-} || -n ${PIP_CONSTRAINT:-} ]]; then
    echo 'Dependency constraints require explicit reconciliation.' >&2; exit 2
  fi
  clean "$UV" lock --project "$ENVROOT/recipe" --python "$(command -v python3)" > "$OUT/resolve.log" 2>&1
else
  cp "$RECIPE_SOURCE/uv.lock" "$ENVROOT/recipe/uv.lock"
fi
clean env UV_PROJECT_ENVIRONMENT="$ENVROOT/venv" "$UV" sync --locked --project "$ENVROOT/recipe" --python "$(command -v python3)" > "$OUT/sync.log" 2>&1
cp "$ENVROOT/recipe/pyproject.toml" "$ENVROOT/recipe/uv.lock" "$OUT/"
clean "$ENVROOT/venv/bin/python" -I - "$OUT" <<'PY'
import importlib.metadata as md,json,pathlib,platform,sys
wanted={'transformers':'5.17.0','mistral-common':'1.12.0','tokenizers':'0.23.2','huggingface-hub':'1.33.0','sentencepiece':'0.2.2','numpy':'2.3.4','scikit-learn':'1.9.1'}
assert all(md.version(k)==v for k,v in wanted.items())
from transformers import AutoTokenizer,MistralCommonBackend
out=pathlib.Path(sys.argv[1]);out.joinpath('manifest.json').write_text(json.dumps({'python':platform.python_version(),'platform':platform.platform(),'packages':wanted,'backend_imports_passed':True,'GPU_requested':False,'weights_loaded':False},sort_keys=True)+'\n')
PY
cd "$ROOT"
exec env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV -u PIP_TARGET -u UV_PROJECT_ENVIRONMENT "$ENVROOT/venv/bin/python" -B "$@"
