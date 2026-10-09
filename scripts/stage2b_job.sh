#!/usr/bin/env bash
# One Stage2b baseline allocation, never Stage2c or populations.
set -euo pipefail
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV UV_PROJECT_ENVIRONMENT UV_PROJECT UV_WORKING_DIRECTORY UV_NO_SYNC PIP_TARGET
: "${SILICO_EXPERIMENT_ARTIFACTS_DIR:?}" "${SILICO_JOB_ENV_DIR:?}" "${SILICO_INPUT_ARTIFACTS_DIR:?}"
: "${SILICO_REUSED_VOLUME_DIR:?CPU staged model cache required}" "${STAGE2B_LAUNCH_INPUTS:?}" "${STAGE2B_LAUNCH_INPUTS_SHA256:?}"
# Backend maximum is 24h per execution; owner cap is 45 GPU-hours cumulatively.
[[ ${STAGE2B_ALLOCATION_LIMIT_SECONDS:-} =~ ^[0-9]{1,6}$ && ${STAGE2B_PREVIOUS_GPU_SECONDS:-} =~ ^[0-9]{1,6}$ ]] || { echo 'Explicit allocation and previous GPU accounting required'; exit 3; }
ALLOC=$((10#$STAGE2B_ALLOCATION_LIMIT_SECONDS)); PREVIOUS=$((10#$STAGE2B_PREVIOUS_GPU_SECONDS))
(( ALLOC>=300 && ALLOC<=86400 && PREVIOUS+ALLOC<=162000 )) || { echo 'Allocation exceeds backend or remaining Stage2b budget'; exit 3; }
OUT=$SILICO_EXPERIMENT_ARTIFACTS_DIR; START=$(date +%s)
ROOT_OUT=$OUT  # Existing CUDA toolchain wrapper uses this output-root name.
export STAGE2B_DEADLINE_EPOCH=$((START+ALLOC-180))
mkdir -p "$OUT/runtime" "$SILICO_JOB_ENV_DIR/tmp"
finish(){ rc=$?; printf '{"exit_code":%s,"command_wall_seconds":%s,"stage":"2b","allocation_limit_seconds":%s,"previous_gpu_seconds":%s,"stage_cap_gpu_seconds":162000,"stage_complete":false}\n' "$rc" "$(( $(date +%s)-START ))" "$ALLOC" "$PREVIOUS" > "$OUT/runtime/wrapper_status.json"; }
trap finish EXIT
export UV_CACHE_DIR="$SILICO_JOB_ENV_DIR/uv-cache" PIP_CACHE_DIR="$SILICO_JOB_ENV_DIR/pip-cache" TMPDIR="$SILICO_JOB_ENV_DIR/tmp"
export HF_HOME="$SILICO_JOB_ENV_DIR/hf" XDG_CACHE_HOME="$SILICO_JOB_ENV_DIR/cache" VLLM_CACHE_ROOT="$SILICO_JOB_ENV_DIR/vllm"
export CUDA_CACHE_PATH="$SILICO_JOB_ENV_DIR/cuda" TORCHINDUCTOR_CACHE_DIR="$SILICO_JOB_ENV_DIR/inductor" TRITON_CACHE_DIR="$SILICO_JOB_ENV_DIR/triton" TORCH_HOME="$SILICO_JOB_ENV_DIR/torch"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=ERROR GLOO_SOCKET_IFNAME=lo
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m pip install --disable-pip-version-check --target "$SILICO_JOB_ENV_DIR/tools" uv==0.12.23 > "$OUT/runtime/bootstrap.log" 2>&1
cd stage2b_job
UV="$SILICO_JOB_ENV_DIR/tools/bin/uv"
export UV_PROJECT_ENVIRONMENT="$SILICO_JOB_ENV_DIR/venv"
(cd stage2_environment && "$UV" sync --locked) > "$OUT/runtime/sync.log" 2>&1
PY="$SILICO_JOB_ENV_DIR/venv/bin/python"
(UV_PROJECT_ENVIRONMENT="$SILICO_JOB_ENV_DIR/stance-venv";export UV_PROJECT_ENVIRONMENT;cd stance_environment;"$UV" sync --locked) > "$OUT/runtime/stance_sync.log" 2>&1
export STANCE_PYTHON="$SILICO_JOB_ENV_DIR/stance-venv/bin/python"
mkdir -p "$OUT/runtime/gpu_environment" "$OUT/runtime/stance_environment"
cp stage2_environment/{pyproject.toml,uv.lock} "$OUT/runtime/gpu_environment/"
cp stance_environment/{pyproject.toml,uv.lock} "$OUT/runtime/stance_environment/"
cp source_identity.json "$OUT/runtime/source_identity.json"
"$PY" - <<'PY' > "$OUT/runtime/cache_bindings.json"
import hashlib,json,os,pathlib
from spectral_security.p1.stage2_cache import attach_model_cache
assert hashlib.sha256(pathlib.Path('stage2_environment/uv.lock').read_bytes()).hexdigest()=='db8e4f5c016751820581039793a47736ab6f1ccf5b2b71630f0e5f6431345fd1'
assert hashlib.sha256(pathlib.Path('stance_environment/uv.lock').read_bytes()).hexdigest()=='ea630feb61c2aa183a0f9a657a269ddd879851c81c134c3ccf061e32cc39fde6'
from spectral_security.p1.stage2b_preparation import model_configs
print(json.dumps(attach_model_cache(os.environ['SILICO_REUSED_VOLUME_DIR'],'outputs/model_cache',os.environ['HF_HOME'],model_configs())))
PY
if ! command -v gcc >/dev/null; then apt-get update > "$OUT/runtime/apt.log" 2>&1; apt-get install -y --no-install-recommends build-essential >> "$OUT/runtime/apt.log" 2>&1; fi
export CC=$(command -v gcc)
source g0_source/scripts/g0_cuda_toolchain.sh
"$PY" - <<'PY' > "$OUT/runtime/gpu_check.json"
import importlib.metadata as m,json,torch
assert torch.cuda.is_available() and torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0);assert p.total_memory>=75*1024**3
assert m.version('kernels')=='0.16.0'
print(json.dumps({'gpu':p.name,'memory_bytes':p.total_memory,'torch':torch.__version__,'cuda':torch.version.cuda,'packages':{n:m.version(n) for n in ('transformers','vllm','mistral-common','kernels','kernels-data','accelerate')}}))
PY
MAX_JOBS=2 "$PY" -c 'from flashinfer.jit.sampling import gen_sampling_module; gen_sampling_module().build_and_load()' > "$OUT/runtime/prewarm.log" 2>&1
cd g0_source
export PYTHONPATH="$PWD/src:$PWD/scripts"
"$STANCE_PYTHON" - <<'PY' > "$OUT/runtime/classifier_check.json"
import hashlib,json,os,pathlib
from spectral_security.p1.stage2_stance import load_stance
p=pathlib.Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR'])/'experiments/exp_01m4c6a7dxetabec5aggbcvz3e/classifier.json'
h=hashlib.sha256(p.read_bytes()).hexdigest();assert h=='cdeeb3d9d250a9e943431b57292a844d0cb675af56a71dea6985d5ba8d86aa40'
assert load_stance(json.loads(p.read_text())).export()
print(json.dumps({'loaded':True,'sha256':h,'fit_performed':False}))
PY
"$PY" scripts/p1_stage2b_launch.py --inputs "$STAGE2B_LAUNCH_INPUTS" --inputs-sha256 "$STAGE2B_LAUNCH_INPUTS_SHA256" --out "$OUT/launch" --workflow-out "$OUT/stage2b" > "$OUT/runtime/launch.log" 2>&1
REQUEST="$OUT/launch/workflow.json"; HASH=$(sha256sum "$REQUEST" | cut -d' ' -f1)
REMAINING=$((STAGE2B_DEADLINE_EPOCH-$(date +%s)))
(( REMAINING>0 )) || { echo 'Setup exhausted cap; stage incomplete'; exit 4; }
timeout --signal=TERM --kill-after=30 "$REMAINING" "$PY" scripts/p1_stage2b_workflow.py --request "$REQUEST" --request-sha256 "$HASH" --out "$OUT/stage2b" --python "$PY" --stance-python "$STANCE_PYTHON" > "$OUT/runtime/workflow.log" 2>&1
printf 'GPU collection finished; release allocation before CPU forecasts/evaluation. Stage2b is not yet scientifically complete.\n'
