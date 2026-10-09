#!/usr/bin/env bash
# Operational wrapper: select an approved, versioned manifest; never alter it in a job.
# Delivery layout: g0_source/ (customer code), g0_environment/ (accepted pyproject + uv.lock).
set -euo pipefail
MODE=${1:?preflight, pilot or full required}
[[ "$MODE" == preflight || "$MODE" == pilot || "$MODE" == full ]] || exit 2
MANIFEST=${G0_MANIFEST_RELATIVE_PATH:-configs/jobs/p1_g0_gatescan.yaml}
case "$MANIFEST" in
  configs/jobs/p1_g0_gatescan.yaml|configs/jobs/p1_g0_gatescan_format_v1.yaml|configs/jobs/p1_g0_gatescan_a2.yaml|configs/jobs/p1_g0c_second_family.yaml|configs/jobs/p1_g0c_eligible.yaml) ;;
  *) echo "Unregistered G0 manifest path"; exit 2 ;;
esac
if [[ "$MANIFEST" == configs/jobs/p1_g0_gatescan_a2.yaml && ${G0_ALLOCATION_LIMIT_SECONDS:-} != 7200 ]]; then
  echo 'A2 requires G0_ALLOCATION_LIMIT_SECONDS=7200 and the matching external allocation ceiling.'
  exit 2
fi
if [[ "$MANIFEST" == configs/jobs/p1_g0c_second_family.yaml || "$MANIFEST" == configs/jobs/p1_g0c_eligible.yaml ]]; then
  if [[ "$MODE" == pilot ]]; then EXPECTED=5400; else EXPECTED=9000; fi
  if [[ "$MODE" != preflight && ${G0_ALLOCATION_LIMIT_SECONDS:-} != "$EXPECTED" ]]; then
    echo 'G0c requires the preregistered allocation ceiling and matching external timeout.'; exit 2
  fi
  [[ "$MODE" != full || "$MANIFEST" == configs/jobs/p1_g0c_eligible.yaml ]] || { echo 'Full G0c requires committed pilot eligibility.'; exit 2; }
  [[ "$MODE" != pilot || "$MANIFEST" == configs/jobs/p1_g0c_second_family.yaml ]] || { echo 'Pilot must include the original five models.'; exit 2; }
fi
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV UV_PROJECT_ENVIRONMENT UV_PROJECT UV_WORKING_DIRECTORY UV_NO_SYNC PIP_TARGET
: "${SILICO_EXPERIMENT_ARTIFACTS_DIR:?}"
export SILICO_JOB_ENV_DIR=${SILICO_JOB_ENV_DIR:-$PWD/.g0-environment}
ROOT_OUT=$SILICO_EXPERIMENT_ARTIFACTS_DIR
mkdir -p "$ROOT_OUT/runtime" "$ROOT_OUT/$MODE"
export UV_CACHE_DIR="$SILICO_JOB_ENV_DIR/uv-cache" PIP_CACHE_DIR="$SILICO_JOB_ENV_DIR/pip-cache"
export TMPDIR="$SILICO_JOB_ENV_DIR/tmp" HF_HOME="$SILICO_JOB_ENV_DIR/hf" XDG_CACHE_HOME="$SILICO_JOB_ENV_DIR/cache"
export VLLM_CACHE_ROOT="$SILICO_JOB_ENV_DIR/vllm" CUDA_CACHE_PATH="$SILICO_JOB_ENV_DIR/cuda"
export TORCHINDUCTOR_CACHE_DIR="$SILICO_JOB_ENV_DIR/inductor" TRITON_CACHE_DIR="$SILICO_JOB_ENV_DIR/triton" TORCH_HOME="$SILICO_JOB_ENV_DIR/torch"
export TQDM_DISABLE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error PYTHONWARNINGS=ignore
export TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=ERROR
# This registered run is single-node; avoid hostname-dependent Gloo interface selection.
export GLOO_SOCKET_IFNAME=lo
mkdir -p "$TMPDIR" "$HF_HOME" "$UV_CACHE_DIR"
START=$(date +%s)
finish() { local code=$?; printf '{"exit_code":%s,"command_wall_seconds":%s,"mode":"%s"}\n' "$code" "$(( $(date +%s) - START ))" "$MODE" > "$ROOT_OUT/runtime/wrapper_status.json"; }
trap finish EXIT
# Repair one environment defect: Triton JIT requires a native C toolchain.
if ! command -v gcc >/dev/null 2>&1; then
  apt-get update >"$ROOT_OUT/runtime/native-toolchain.log" 2>&1
  apt-get install -y --no-install-recommends build-essential >>"$ROOT_OUT/runtime/native-toolchain.log" 2>&1
fi
export CC="$(command -v gcc)"
"$CC" --version >"$ROOT_OUT/runtime/compiler-version.txt"
python3 -m pip install --disable-pip-version-check --target "$SILICO_JOB_ENV_DIR/tools" uv==0.12.23 >"$ROOT_OUT/runtime/install_uv.log" 2>&1
export UV_PROJECT_ENVIRONMENT="$SILICO_JOB_ENV_DIR/venv"
if [[ ! -f g0_environment/uv.lock && -n ${G0_LOCK_RELATIVE_PATH:-} ]]; then
  cp "${SILICO_INPUT_ARTIFACTS_DIR:?}/$G0_LOCK_RELATIVE_PATH" g0_environment/uv.lock
fi
[[ -f g0_environment/uv.lock ]] || { echo 'Missing accepted dependency lock; refusing resolution in a GPU job.'; exit 3; }
(cd g0_environment && "$SILICO_JOB_ENV_DIR/tools/bin/uv" sync --locked) >"$ROOT_OUT/runtime/sync.log" 2>&1
cp g0_environment/uv.lock g0_environment/pyproject.toml "$ROOT_OUT/runtime/"
PY="$SILICO_JOB_ENV_DIR/venv/bin/python"
"$PY" - <<'PY'
import ctypes,json,os,pathlib,subprocess,sysconfig
root=pathlib.Path(os.environ['TMPDIR']); source=root/'compiler_probe.c'; library=root/'compiler_probe.so'
source.write_text('#include <Python.h>\nint probe(void) { return PY_MAJOR_VERSION; }\n')
subprocess.run([os.environ['CC'],'-shared','-fPIC','-I'+sysconfig.get_paths()['include'],str(source),'-o',str(library)],check=True)
assert ctypes.CDLL(str(library)).probe()==3
out=pathlib.Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])/'runtime'
(out/'compiler_probe.json').write_text(json.dumps({'compiler':os.environ['CC'],'python_include':sysconfig.get_paths()['include'],'shared_library_compile_and_load':'passed'}))
print('Native C compiler and Python headers verified.')
PY
source g0_source/scripts/g0_cuda_toolchain.sh
if [[ "$MODE" == preflight ]]; then
  cp g0_source_identity.json "$ROOT_OUT/runtime/source_identity.json"
  cd g0_source
  PYTHONPATH=src "$PY" -m pytest -q tests >"$ROOT_OUT/runtime/tests.log" 2>&1
  export SILICO_EXPERIMENT_ARTIFACTS_DIR="$ROOT_OUT/mock"
  "$PY" scripts/silico_run.py --manifest "$MANIFEST" --mock --pilot >"$ROOT_OUT/runtime/mock.log" 2>&1
  "$PY" - <<'PY'
import json,os,pathlib
s=json.loads((pathlib.Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])/'status.json').read_text())
assert all(x['status']=='ok' for x in s['models']), 'Mock child failed'
print('Original CPU tests and all mock pilot children passed.')
PY
  exit 0
fi
"$PY" - <<'PY'
import importlib.metadata as m,json,os,pathlib,subprocess,torch
out=pathlib.Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])/'runtime'
assert torch.cuda.is_available(), 'CUDA unavailable in the selected workload environment'
assert torch.cuda.device_count()==1, 'This G0 submission is authorized for one GPU'
p=torch.cuda.get_device_properties(0)
assert p.total_memory >= 75*1024**3, 'Expected an 80GB-class GPU'
paths={k:str(pathlib.Path(os.environ[k]).resolve()) for k in ['SILICO_JOB_ENV_DIR','HF_HOME','TMPDIR','UV_CACHE_DIR','SILICO_EXPERIMENT_ARTIFACTS_DIR']}
for key in ['HF_HOME','TMPDIR','UV_CACHE_DIR']:
 path=pathlib.Path(paths[key]); assert path.is_relative_to(pathlib.Path(paths['SILICO_JOB_ENV_DIR']))
 path.mkdir(parents=True,exist_ok=True); probe=path/'.writable';probe.write_text('ok');probe.unlink()
subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],check=True,stdout=(out/'gpu_identity.csv').open('w'))
x={'gpu':p.name,'memory_bytes':p.total_memory,'gpu_count':torch.cuda.device_count(),'torch':torch.__version__,'torch_cuda':torch.version.cuda,'packages':{k:m.version(k) for k in ['vllm','transformers','numpy','scipy','huggingface-hub']},'paths':paths,'storage_check':'owner-approved growing-volume placement and writability; no df capacity inference','hf_token_present':bool(os.environ.get('HF_TOKEN'))}
(out/'environment.json').write_text(json.dumps(x,indent=2));print('GPU environment and growing-volume cache/output paths verified.')
PY
cp "g0_source/$MANIFEST" "$ROOT_OUT/runtime/manifest.yaml"
if [[ "$MANIFEST" == configs/jobs/p1_g0_gatescan_format_v1.yaml || "$MANIFEST" == configs/jobs/p1_g0_gatescan_a2.yaml ]]; then
  cp g0_source/prereg/P1-00b-a1-tool-format.md "$ROOT_OUT/runtime/prereg_amendment.md"
fi
if [[ "$MANIFEST" == configs/jobs/p1_g0_gatescan_a2.yaml ]]; then
  cp g0_source/prereg/P1-00b-a2-exclusion.md "$ROOT_OUT/runtime/prereg_a2.md"
  cp g0_source/configs/jobs/p1_g0_a2_projection.json "$ROOT_OUT/runtime/projection.json"
fi
cp g0_source/prereg/P1-00b-silico-gate.md "$ROOT_OUT/runtime/prereg.md"
if [[ "$MANIFEST" == configs/jobs/p1_g0c_second_family.yaml || "$MANIFEST" == configs/jobs/p1_g0c_eligible.yaml ]]; then
  cp g0_source/prereg/P1-00d-second-family.md "$ROOT_OUT/runtime/prereg_g0c.md"
  if [[ "$MODE" == full ]]; then cp g0_source/results/p1/g0c/pilot_eligibility.json "$ROOT_OUT/runtime/pilot_eligibility.json"; fi
fi
if [[ -f g0_source_identity.json ]]; then cp g0_source_identity.json "$ROOT_OUT/runtime/source_identity.json"; fi
# Fail before expensive model loads if the native sampling kernel cannot build/load.
MAX_JOBS=2 "$PY" -c 'from flashinfer.jit.sampling import gen_sampling_module; gen_sampling_module().build_and_load(); print("Sampling kernel build/load passed.")' >"$ROOT_OUT/runtime/sampling-prewarm.log" 2>&1
cd g0_source
ARGS=(); [[ "$MODE" == pilot ]] && ARGS+=(--pilot)
if [[ -n ${G0_ALLOCATION_LIMIT_SECONDS:-} ]]; then
  REMAINING=$(( START + G0_ALLOCATION_LIMIT_SECONDS - 300 - $(date +%s) ))
  if (( REMAINING <= 60 )); then echo 'Allocation setup exhausted the launch window; no inference started.'; exit 4; fi
  ARGS+=(--max-runtime-seconds "$REMAINING")
fi
export SILICO_EXPERIMENT_ARTIFACTS_DIR="$ROOT_OUT/$MODE"
"$PY" scripts/silico_run.py --manifest "$MANIFEST" "${ARGS[@]}" >"$ROOT_OUT/runtime/runner.log" 2>&1
"$PY" - <<'PY'
import json,os,pathlib
p=pathlib.Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR']); s=json.loads((p/'status.json').read_text())
print(json.dumps({'run_id':s['run_id'],'wall_seconds':s['wall_seconds'],'children':[{'repo':x['repo'],'status':x['status']} for x in s['models']]}))
# A zero exit from the registered parent alone is not evidence that its children succeeded.
if s['pilot']:
 assert all(x['status']=='ok' for x in s['models']), 'At least one pilot model child failed; inspect preserved logs and partial results.'
else:
 print(json.dumps({'coverage_complete':s['coverage']['complete'],'missing_model_variant_settings':len(s['coverage']['missing_model_variant_settings']),'interpretation':'Runtime failures/skips are coverage, not scientific negatives.'}))
PY
