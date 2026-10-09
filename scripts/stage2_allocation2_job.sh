#!/usr/bin/env bash
# One bounded allocation; exact source/reader inventory and two isolated locks.
set -euo pipefail
MODE=${1:?mock or allocation2}
[[ "$MODE" == mock || "$MODE" == allocation2 ]] || exit 2
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV UV_PROJECT_ENVIRONMENT UV_PROJECT UV_WORKING_DIRECTORY UV_NO_SYNC PIP_TARGET
: "${SILICO_EXPERIMENT_ARTIFACTS_DIR:?}" "${SILICO_JOB_ENV_DIR:?}" "${SILICO_INPUT_ARTIFACTS_DIR:?}"
ROOT_OUT=$SILICO_EXPERIMENT_ARTIFACTS_DIR
START=$(date +%s)
if [[ "$MODE" == allocation2 ]]; then
  [[ ${STAGE2_ALLOCATION_LIMIT_SECONDS:-} == 21600 ]] || { echo 'Allocation2 requires matching 21600-second provider ceiling.'; exit 3; }
  LIMIT=21600
else LIMIT=3600; fi
export STAGE2_DEADLINE_EPOCH=$((START+LIMIT-120))
mkdir -p "$ROOT_OUT/runtime" "$SILICO_JOB_ENV_DIR/tmp"
finish() { local rc=$?; printf '{"exit_code":%s,"command_wall_seconds":%s,"mode":"%s","allocation_limit_seconds":%s}\n' "$rc" "$(( $(date +%s)-START ))" "$MODE" "$LIMIT" >"$ROOT_OUT/runtime/wrapper_status.json"; }
trap finish EXIT
export UV_CACHE_DIR="$SILICO_JOB_ENV_DIR/uv-cache" PIP_CACHE_DIR="$SILICO_JOB_ENV_DIR/pip-cache" TMPDIR="$SILICO_JOB_ENV_DIR/tmp"
export HF_HOME="$SILICO_JOB_ENV_DIR/hf" XDG_CACHE_HOME="$SILICO_JOB_ENV_DIR/cache" VLLM_CACHE_ROOT="$SILICO_JOB_ENV_DIR/vllm"
export CUDA_CACHE_PATH="$SILICO_JOB_ENV_DIR/cuda" TORCHINDUCTOR_CACHE_DIR="$SILICO_JOB_ENV_DIR/inductor" TRITON_CACHE_DIR="$SILICO_JOB_ENV_DIR/triton" TORCH_HOME="$SILICO_JOB_ENV_DIR/torch"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=ERROR GLOO_SOCKET_IFNAME=lo
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[[ -f stage2_environment/uv.lock && -f stance_environment/uv.lock ]] || exit 3
python3 -m pip install --disable-pip-version-check --target "$SILICO_JOB_ENV_DIR/tools" uv==0.12.23 >"$ROOT_OUT/runtime/bootstrap.log" 2>&1
UV="$SILICO_JOB_ENV_DIR/tools/bin/uv"
export UV_PROJECT_ENVIRONMENT="$SILICO_JOB_ENV_DIR/venv"
(cd stage2_environment && "$UV" sync --locked) >"$ROOT_OUT/runtime/sync.log" 2>&1
PY="$SILICO_JOB_ENV_DIR/venv/bin/python"
# The classifier keeps its accepted numerical stack without touching inference pins.
(UV_PROJECT_ENVIRONMENT="$SILICO_JOB_ENV_DIR/stance-venv"; export UV_PROJECT_ENVIRONMENT; cd stance_environment; "$UV" sync --locked) >"$ROOT_OUT/runtime/stance_sync.log" 2>&1
export STANCE_PYTHON="$SILICO_JOB_ENV_DIR/stance-venv/bin/python"
mkdir -p "$ROOT_OUT/runtime/gpu_environment" "$ROOT_OUT/runtime/stance_environment"
cp stage2_environment/{pyproject.toml,uv.lock} "$ROOT_OUT/runtime/gpu_environment/"
cp stance_environment/{pyproject.toml,uv.lock} "$ROOT_OUT/runtime/stance_environment/"
cp g0_source_identity.json "$ROOT_OUT/runtime/source_identity.json"
: "${SILICO_REUSED_VOLUME_DIR:?CPU-staged cache required}" "${STAGE2_REUSED_CACHE_RELATIVE:?Cache path required}"
"$PY" - <<'PY' >"$ROOT_OUT/runtime/cache_bindings.json"
import hashlib,json,os,pathlib,yaml
from spectral_security.p1.stage2_cache import attach_model_cache
assert hashlib.sha256(pathlib.Path('stage2_environment/uv.lock').read_bytes()).hexdigest()=='db8e4f5c016751820581039793a47736ab6f1ccf5b2b71630f0e5f6431345fd1'
assert hashlib.sha256(pathlib.Path('stance_environment/uv.lock').read_bytes()).hexdigest()=='ea630feb61c2aa183a0f9a657a269ddd879851c81c134c3ccf061e32cc39fde6'
models=yaml.safe_load(pathlib.Path('g0_source/configs/jobs/p1_02_allocation2.yaml').read_text())['models']
print(json.dumps(attach_model_cache(os.environ['SILICO_REUSED_VOLUME_DIR'],os.environ['STAGE2_REUSED_CACHE_RELATIVE'],os.environ['HF_HOME'],models)))
PY
if [[ "$MODE" == allocation2 ]]; then
  if ! command -v gcc >/dev/null; then apt-get update >"$ROOT_OUT/runtime/apt.log" 2>&1; apt-get install -y --no-install-recommends build-essential >>"$ROOT_OUT/runtime/apt.log" 2>&1; fi
  export CC=$(command -v gcc)
  source g0_source/scripts/g0_cuda_toolchain.sh
  "$PY" - <<'PY' >"$ROOT_OUT/runtime/gpu_check.json"
import importlib.metadata as m,json,torch
assert torch.cuda.is_available() and torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0);assert p.total_memory>=75*1024**3
assert m.version('kernels')=='0.16.0'
print(json.dumps({'gpu':p.name,'memory_bytes':p.total_memory,'torch':torch.__version__,'cuda':torch.version.cuda,'kernels':m.version('kernels'),'kernels_data':m.version('kernels-data')}))
PY
  MAX_JOBS=2 "$PY" -c 'from flashinfer.jit.sampling import gen_sampling_module; gen_sampling_module().build_and_load()' >"$ROOT_OUT/runtime/prewarm.log" 2>&1
fi
cd g0_source
export PYTHONPATH="$PWD/src"
if [[ "$MODE" == mock ]]; then
  "$PY" -m pytest -q tests/test_stage2_protocol.py tests/test_stage2_allocation2.py tests/test_stage2_controller.py tests/test_stage2_generation.py tests/test_stage2_readers.py tests/test_stage2_capture.py tests/test_stage2_replay.py >"$ROOT_OUT/runtime/tests.log" 2>&1
fi
# Exact checkpoint must load in its original numerical environment before GPU work.
"$STANCE_PYTHON" - <<'PY' >"$ROOT_OUT/runtime/classifier_check.json"
import hashlib,json,os,pathlib
from spectral_security.p1.stage2_stance import load_stance
p=pathlib.Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR'])/'experiments/exp_01m4c6a7dxetabec5aggbcvz3e/classifier.json'
h=hashlib.sha256(p.read_bytes()).hexdigest();assert h=='cdeeb3d9d250a9e943431b57292a844d0cb675af56a71dea6985d5ba8d86aa40'
f=load_stance(json.loads(p.read_text()));assert f.export()
print(json.dumps({'loaded':True,'sha256':h,'fit_performed':False}))
PY
ARGS=(); [[ "$MODE" == mock ]] && ARGS+=(--mock)
REMAINING=$((STAGE2_DEADLINE_EPOCH-$(date +%s)))
(( REMAINING>0 )) || { echo 'Setup exhausted allocation; incomplete, no generation.'; exit 4; }
timeout --signal=TERM --kill-after=30 "$REMAINING" "$PY" scripts/p1_stage2_allocation2.py --manifest configs/jobs/p1_02_allocation2.yaml --out "$ROOT_OUT/allocation2" "${ARGS[@]}" >"$ROOT_OUT/runtime/runner.log" 2>&1
printf 'Allocation 2 command finished (%s); inspect status, denominators and capture receipts before scientific interpretation.\n' "$MODE"
