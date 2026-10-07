#!/usr/bin/env bash
# Stage2 allocation1; source/customer code and accepted isolated lock are delivered.
set -euo pipefail
MODE=${1:?mock or allocation1}
[[ "$MODE" == mock || "$MODE" == allocation1 ]] || exit 2
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV UV_PROJECT_ENVIRONMENT UV_PROJECT UV_WORKING_DIRECTORY UV_NO_SYNC PIP_TARGET
: "${SILICO_EXPERIMENT_ARTIFACTS_DIR:?}" "${SILICO_JOB_ENV_DIR:?}"
ROOT_OUT=$SILICO_EXPERIMENT_ARTIFACTS_DIR
mkdir -p "$ROOT_OUT/runtime" "$SILICO_JOB_ENV_DIR/tmp"
START=$(date +%s)
finish() { local rc=$?; printf '{"exit_code":%s,"command_wall_seconds":%s,"mode":"%s"}\n' "$rc" "$(( $(date +%s)-START ))" "$MODE" >"$ROOT_OUT/runtime/wrapper_status.json"; }
trap finish EXIT
export UV_CACHE_DIR="$SILICO_JOB_ENV_DIR/uv-cache" PIP_CACHE_DIR="$SILICO_JOB_ENV_DIR/pip-cache" TMPDIR="$SILICO_JOB_ENV_DIR/tmp"
export HF_HOME="$SILICO_JOB_ENV_DIR/hf" XDG_CACHE_HOME="$SILICO_JOB_ENV_DIR/cache" VLLM_CACHE_ROOT="$SILICO_JOB_ENV_DIR/vllm"
export CUDA_CACHE_PATH="$SILICO_JOB_ENV_DIR/cuda" TORCHINDUCTOR_CACHE_DIR="$SILICO_JOB_ENV_DIR/inductor" TRITON_CACHE_DIR="$SILICO_JOB_ENV_DIR/triton" TORCH_HOME="$SILICO_JOB_ENV_DIR/torch"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=ERROR GLOO_SOCKET_IFNAME=lo
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[[ -f stage2_environment/uv.lock ]] || { echo 'Accepted lock missing'; exit 3; }
python3 -m pip install --disable-pip-version-check --target "$SILICO_JOB_ENV_DIR/tools" uv==0.12.23 >"$ROOT_OUT/runtime/bootstrap.log" 2>&1
export UV_PROJECT_ENVIRONMENT="$SILICO_JOB_ENV_DIR/venv"
(cd stage2_environment && "$SILICO_JOB_ENV_DIR/tools/bin/uv" sync --locked) >"$ROOT_OUT/runtime/sync.log" 2>&1
PY="$SILICO_JOB_ENV_DIR/venv/bin/python"
cp stage2_environment/{pyproject.toml,uv.lock} "$ROOT_OUT/runtime/"
if [[ "$MODE" == allocation1 ]]; then
  [[ ${STAGE2_ALLOCATION_LIMIT_SECONDS:-} == 7200 ]] || { echo 'Allocation1 requires matching7200second external ceiling.'; exit 3; }
  : "${SILICO_REUSED_VOLUME_DIR:?CPU-staged model volume required}" "${STAGE2_REUSED_CACHE_RELATIVE:?Verified cache path required}"
  "$PY" - <<'PY' >"$ROOT_OUT/runtime/cache_bindings.json"
import json,os,pathlib,yaml
from spectral_security.p1.stage2_cache import attach_model_cache
models=yaml.safe_load(pathlib.Path('g0_source/configs/jobs/p1_02_allocation1.yaml').read_text())['models']
print(json.dumps(attach_model_cache(os.environ['SILICO_REUSED_VOLUME_DIR'],os.environ['STAGE2_REUSED_CACHE_RELATIVE'],os.environ['HF_HOME'],models)))
PY
  if ! command -v gcc >/dev/null; then apt-get update >"$ROOT_OUT/runtime/apt.log" 2>&1; apt-get install -y --no-install-recommends build-essential >>"$ROOT_OUT/runtime/apt.log" 2>&1; fi
  export CC=$(command -v gcc)
  source g0_source/scripts/g0_cuda_toolchain.sh
  "$PY" - <<'PY' >"$ROOT_OUT/runtime/gpu_check.json"
import json,torch
assert torch.cuda.is_available() and torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0); assert p.total_memory>=75*1024**3
print(json.dumps({'gpu':p.name,'memory_bytes':p.total_memory,'torch':torch.__version__,'cuda':torch.version.cuda}))
PY
  MAX_JOBS=2 "$PY" -c 'from flashinfer.jit.sampling import gen_sampling_module; gen_sampling_module().build_and_load()' >"$ROOT_OUT/runtime/prewarm.log" 2>&1
fi
cp g0_source_identity.json "$ROOT_OUT/runtime/source_identity.json"
cd g0_source
PYTHONPATH=src "$PY" -m pytest -q tests/test_stage2_protocol.py tests/test_stage2_capture.py tests/test_stage2_annotation.py tests/test_stage2_generation.py tests/test_stage2_replay.py tests/test_stage2_cache.py tests/test_stage2_instrumentation.py >"$ROOT_OUT/runtime/tests.log" 2>&1
ARGS=(); [[ "$MODE" == mock ]] && ARGS+=(--mock)
if [[ "$MODE" == allocation1 ]]; then REMAINING=$(( START+7200-180-$(date +%s) )); else REMAINING=1200; fi
(( REMAINING>0 )) || { echo 'Setup exhausted allocation; no source generation.'; exit 4; }
timeout --signal=TERM --kill-after=30 "$REMAINING" "$PY" scripts/p1_stage2_sources.py --manifest configs/jobs/p1_02_allocation1.yaml --out "$ROOT_OUT/sources" "${ARGS[@]}" >"$ROOT_OUT/runtime/runner.log" 2>&1
"$PY" - <<'PY'
import json,os,pathlib
s=json.loads((pathlib.Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])/'sources/status.json').read_text()); assert s['complete']
print(json.dumps({'allocation1_complete':True,'mock':s['mock'],'activation_arms_excluded':s.get('activation_arms_excluded',[]),'seconds':s['elapsed_seconds']}))
PY
