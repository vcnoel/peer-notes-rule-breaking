#!/usr/bin/env python3
"""Run the approved CPU follow-ups, keeping all evidence outside the worktree."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ["SILICO_EXPERIMENT_ARTIFACTS_DIR"])
RUNTIME = OUT / "runtime"


def save(name, value):
    path = RUNTIME / name
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def main():
    import numpy
    import scipy
    RUNTIME.mkdir(parents=True, exist_ok=True)
    (OUT / "results").mkdir(exist_ok=True)
    save("environment.json", {"python": platform.python_version(), "executable": sys.executable,
         "numpy": numpy.__version__, "numpy_origin": numpy.__file__,
         "scipy": scipy.__version__, "scipy_origin": scipy.__file__,
         "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
         "protocol_sha256": hashlib.sha256((ROOT / "prereg/P1-00c-cpu-v6.md").read_bytes()).hexdigest(),
         "source": json.loads((ROOT / "source_identity.json").read_text())})
    with (RUNTIME / "tests.log").open("w") as log:
        checked = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_evolution_v6.py",
                                  "tests/test_kernel_power_v6.py", "tests/test_stein_v6.py"],
                                 cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if checked.returncode:
        save("status.json", {"tests_exit_code": checked.returncode, "sections": []})
        return checked.returncode
    # One registered seed is timed, retained, and resumed by the full run. This
    # measures workload cost without inspecting pass rates or altering settings.
    from spectral_security.p1 import stein_v6 as stein
    config = stein.Config()
    start = time.monotonic()
    stein.run_seed_job((config, "gaussian", 0, stein.provenance(config), OUT / "resume/stein_v6"))
    seconds = time.monotonic() - start
    save("timing.json", {"stein_first_registered_seed_seconds": seconds,
         "stein_ideal_eight_worker_seconds": seconds * 400 / 8,
         "caveat": "Single-seed timing excludes contention; t4 quadrature can cost more. No result-based tuning."})
    sections = []
    for name, command in (
        ("evolution_v6", ["scripts/p1_evolution_sim.py", "--v6"]),
        ("kernel_power_v6", ["scripts/p1_kernel_power.py"]),
        ("stein_v6", ["scripts/p1_stein_sim.py", "--v6"]),
    ):
        start = time.monotonic()
        args = [sys.executable, *command, "--out", str(OUT / "results" / f"{name}.json"),
                "--resume-dir", str(OUT / "resume" / name), "--workers", "8"]
        with (RUNTIME / f"{name}.log").open("w") as log:
            result = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        sections.append({"name": name, "command": args, "exit_code": result.returncode,
                         "wall_seconds": time.monotonic() - start})
        save("status.json", {"tests_exit_code": 0, "sections": sections})
        print(f"{name}: exit={result.returncode}; durable results and seed records retained", flush=True)
    return int(any(s["exit_code"] for s in sections))


if __name__ == "__main__":
    raise SystemExit(main())
