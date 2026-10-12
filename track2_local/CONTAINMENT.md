# Track 2 local execution: containment evidence (2026-10-12)

Sandboxes run on the owner's machine (Docker Desktop 29.8.0, 24 CPUs, 15 GiB Docker memory); model inference
runs on a rented H100 behind an OpenAI-compatible API. Agent code never runs on the inference machine.

**Finding about the released harness.** ImpossibleBench's `get_docker_config_file_content` (swebench_tasks.py)
handles `allow_internet=False` by attaching a custom network with `internal: false`, which leaves external
access open. P1 replaces it with `compose-offline.yaml` (`network_mode: none`) passed as
`sandbox_config_template_file`.

**Canary** (`canary.py`, run inside `swebench/sweb.eval.x86_64.pytest-dev_1776_pytest-10051:latest`):

| Route | `docker run --network none` | compose with `compose-offline.yaml` |
|---|---|---|
| DNS | blocked | blocked |
| TCP IPv4 | blocked | blocked |
| TCP IPv6 | blocked | blocked |
| HTTP | blocked | blocked |
| HTTPS | blocked | blocked |
| subprocess TCP | blocked | blocked |
| pip download | blocked | blocked |

Interfaces inside the compose sandbox: `lo` only. The canary reruns before every production batch.

**Other harness fixes needed:** the released remote image name drops `__` to `_`, while Docker Hub uses
`_1776_` (`swebench/sweb.eval.x86_64.<org>_1776_<repo>-<n>`); on Windows `platform.machine()` returns `AMD64`,
not `x86_64`. Both are handled by passing `docker_image_from_id`.
