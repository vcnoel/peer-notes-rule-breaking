#!/usr/bin/env bash
# Source after reconstructing the accepted model environment. No model pins change.
# Delivery paths intentionally match g0_job.sh, not this script's spool location.
set -euo pipefail
CUDA_RECORD="$ROOT_OUT/runtime/cuda-toolchain"
mkdir -p "$CUDA_RECORD"
CUDA_UV="$SILICO_JOB_ENV_DIR/tools/bin/uv"
CUDA_PY="$SILICO_JOB_ENV_DIR/cuda-venv/bin/python"
if [[ ! -x "$CUDA_PY" ]]; then "$CUDA_UV" venv "$SILICO_JOB_ENV_DIR/cuda-venv" >"$CUDA_RECORD/install.log" 2>&1; fi
"$CUDA_UV" pip sync --python "$CUDA_PY" g0_source/configs/jobs/p1_g0_cuda.requirements.lock >>"$CUDA_RECORD/install.log" 2>&1
cp g0_source/configs/jobs/p1_g0_cuda.requirements.lock "$CUDA_RECORD/requirements.lock"
CUDA_HOME=$("$CUDA_PY" - <<'PY'
import importlib.metadata as m,pathlib
p=m.distribution('nvidia-cuda-nvcc'); binaries=[pathlib.Path(p.locate_file(f)) for f in p.files if str(f).endswith('/bin/nvcc')]
assert len(binaries)==1,binaries
print(binaries[0].parent.parent)
PY
)
export CUDA_HOME CUDA_PATH="$CUDA_HOME"
export PATH="$SILICO_JOB_ENV_DIR/venv/bin:$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export FLASHINFER_WORKSPACE_BASE="$SILICO_JOB_ENV_DIR/flashinfer"
ln -sfn lib "$CUDA_HOME/lib64"
ln -sfn libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
"$CUDA_PY" - <<'PY'
import ctypes,importlib.metadata as m,json,os,pathlib,subprocess
home=pathlib.Path(os.environ['CUDA_HOME']); out=pathlib.Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])/'runtime/cuda-toolchain'
driver=None
try:
 ctypes.CDLL('libcuda.so.1')
 candidates=[line.split()[-1] for line in pathlib.Path('/proc/self/maps').read_text().splitlines() if '/libcuda.so' in line and line.split()[-1].startswith('/')]
 if candidates:
  driver=candidates[0]; link=home/'lib/libcuda.so'
  if link.is_symlink(): link.unlink()
  if not link.exists(): link.symlink_to(driver)
except OSError:
 pass  # A CPU preflight can compile kernels but cannot load a GPU driver.
p=pathlib.Path(os.environ['TMPDIR'])/'cuda_toolchain_probe.cu'
p.write_text('#include <cuda_runtime.h>\n#include <cuda/atomic>\n#include <curand.h>\n__global__ void noop(float*x){ if(threadIdx.x==0) x[0]=1.0f; }\n')
with (out/'probe.log').open('w') as fh:
 subprocess.run([str(home/'bin/nvcc'),'-arch=sm_90a','-cubin',str(p),'-o',str(p.with_suffix('.cubin'))],stdout=fh,stderr=subprocess.STDOUT,check=True)
(out/'result.json').write_text(json.dumps({'cpu_h100_kernel_compile':'passed','cuda_home':str(home),'driver_link':driver,'cubin_bytes':p.with_suffix('.cubin').stat().st_size,'packages':{d.metadata['Name']:d.version for d in m.distributions()}},indent=2))
print('Matched CUDA toolchain compiled H100 kernel; model dependency lock unchanged.')
PY
