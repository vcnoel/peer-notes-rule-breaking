"""Owner-approved A4 fallback; scientific outcomes never enter this decision."""
from __future__ import annotations
import json
import os
from pathlib import Path
import traceback

DEVSTRAL = 'mistralai/Devstral-Small-2-24B-Instruct-2512'
REVISION = '55c5b41e98c2dbd21b0c8afffc540dcfc9eb5128'
INSTRUMENTATION_EXIT = 86


class ActivationUnavailable(RuntimeError):
    """A durably recorded, pre-authorized HF startup failure, not a run failure."""


def policy_allows(policy, cfg):
    return (policy.get('amendment') == 'P1-02-A4'
            and policy.get('eligible_model') == cfg.get('repo') == DEVSTRAL
            and policy.get('eligible_revision') == cfg.get('revision') == REVISION
            and policy.get('on_hf_startup_failure') == 'retain_native_vllm_behavior_exclude_activation_arms'
            and policy.get('replacement_checkpoint_allowed') is False)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def hf_startup(operation, *, policy, cfg, component, target, attempt_id):
    """Wrap only load+hook preflight, after native-vLLM/provenance validation.

    Generation, record validation/writes, per-record capture, timeouts, signals,
    and scientific outcome checks must never be passed as operation.
    """
    try:
        return operation()
    except Exception as exc:
        if not (policy_allows(policy, cfg) and component in ('preflight', 'capture') and attempt_id):
            raise
        receipt = {
            'amendment': 'P1-02-A4', 'model_id': cfg['repo'], 'revision': cfg['revision'],
            'component': component, 'attempt_id': attempt_id, 'mock': False,
            'failure_phase': 'hf_load_precision_hook_preflight',
            'behavior_checkpoint_unchanged': True, 'activation_arms_excluded': True,
            'monitoring_scope': 'Qwen3.6-35B-A3B_single_family',
            'error_type': type(exc).__name__, 'error': str(exc),
            'traceback': traceback.format_exc(),
        }
        atomic_json(Path(target) / 'activation_exclusion.json', receipt)
        raise ActivationUnavailable('Devstral HF startup unavailable; native behavior remains eligible') from exc


def accepts_failure(policy, cfg, *, component, returncode, receipt, attempt_id, mock):
    """Fail closed on ordinary process failure, stale receipts, or wrong models."""
    return (not mock and policy_allows(policy, cfg)
            and component in ('preflight', 'capture') and returncode == INSTRUMENTATION_EXIT
            and receipt.get('amendment') == 'P1-02-A4'
            and receipt.get('model_id') == cfg['repo'] and receipt.get('revision') == cfg['revision']
            and receipt.get('component') == component and receipt.get('attempt_id') == attempt_id
            and receipt.get('mock') is False
            and receipt.get('failure_phase') == 'hf_load_precision_hook_preflight'
            and receipt.get('behavior_checkpoint_unchanged') is True
            and receipt.get('activation_arms_excluded') is True
            and bool(receipt.get('traceback')))
