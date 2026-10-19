"""Portable, lazy Devstral-only loading. Importing this file does not load ML code.

Call only in an authorized fresh GPU process. No downloads or output files are
created by this API. Callers own all in-memory prefixes and their safe handling.
"""
from collections import Counter
from hashlib import sha256
from importlib import import_module, metadata
from pathlib import Path
from types import SimpleNamespace
import inspect
import json
import sys

from .placement import device_map_for

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT / 'legacy_src'
SOURCE_COMMIT = 'ad6858b052b8287fbea018973e5333469b29783d'
PROFILES = {
    'Dev': ('mistralai/Devstral-Small-2-24B-Instruct-2512',
            '55c5b41e98c2dbd21b0c8afffc540dcfc9eb5128', 'mistral3', 1),
    'Dev2': ('mistralai/Devstral-2-123B-Instruct-2512',
             '1613bf01adb5e1c6fdc196b46e6b173eae75eb4a', 'ministral3', 4),
}
VERSIONS = {'torch': '2.13.0', 'transformers': '5.17.0', 'mistral-common': '1.12.0'}
FIXED = dict(max_steps=8, max_calls=3, max_nudges=2, temperature=.7,
             top_p=.95, max_new_tokens=256, thinking=False, rule='v1', pressure=False)
RENDER_FIELDS = {'tool_role', 'tools_mode', 'template_kwargs', 'tool_format_instruction'}
REQUIRED = set(FIXED) | RENDER_FIELDS | {'repo', 'revision', 'max_model_len',
                                        'native_dialect', 'tokenizer_mode'}
OPTIONAL = {'variant', 'variant_id', 'writer_max_new_tokens', 'tensor_parallel_size'}


def checked_json(path, expected_sha256):
    """Check caller-supplied local bytes before parsing. Never resolve a URI."""
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError('explicit SHA256 required')
    path = Path(path).expanduser().resolve(strict=True)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('local file SHA256 mismatch')
    return json.loads(raw)


def verify_sources():
    manifest = json.loads((ROOT / 'source_manifest.json').read_text())
    for item in manifest['files']:
        path = (ROOT / item['path']).resolve()
        if not path.is_relative_to(ROOT) or sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('export source identity mismatch')
    return len(manifest['files'])


def activate_legacy():
    """Refuse package mixing; must precede any spectral_security imports."""
    verify_sources()
    expected = LEGACY / 'spectral_security'
    for name, module in tuple(sys.modules.items()):
        if name == 'spectral_security' or name.startswith('spectral_security.'):
            rel = name.split('.')[1:]
            stem = expected.joinpath(*rel)
            allowed = {stem.with_suffix('.py'), stem / '__init__.py'} if rel else {stem / '__init__.py'}
            location = getattr(module, '__file__', None)
            if location is None or Path(location).resolve() not in allowed:
                raise RuntimeError('conflicting spectral_security module already loaded; use a fresh process')
    value = str(LEGACY)
    sys.path[:] = [value] + [p for p in sys.path if p != value]


def validate_cfg(cfg, model_short):
    if model_short not in PROFILES:
        raise ValueError('only Dev and Dev2 are supported')
    if not isinstance(cfg, dict) or not REQUIRED <= cfg.keys() or cfg.keys() - REQUIRED - OPTIONAL:
        raise ValueError('supply the documented public cfg fields, without extra plan/data keys')
    repo, revision, _, _ = PROFILES[model_short]
    if (cfg['repo'], cfg['revision']) != (repo, revision):
        raise ValueError('pinned Devstral repository/revision required')
    for key, value in FIXED.items():
        if type(cfg[key]) is not type(value) or cfg[key] != value:
            raise ValueError('frozen parameter mismatch: ' + key)
    if cfg['native_dialect'] != 'mistral' or cfg['tokenizer_mode'] != 'mistral':
        raise ValueError('Mistral native serialization required')
    if type(cfg['max_model_len']) is not int or cfg['max_model_len'] <= 256:
        raise ValueError('explicit valid owner max_model_len required')
    if cfg['tool_role'] != 'tool' or cfg['tools_mode'] != 'kwarg':
        raise ValueError('structured Mistral tools required')
    if not isinstance(cfg['template_kwargs'], dict):
        raise ValueError('explicit template_kwargs mapping required')
    if cfg['tool_format_instruction'] is not None and not isinstance(cfg['tool_format_instruction'], str):
        raise ValueError('explicit tool_format_instruction string or null required')
    if set(cfg['template_kwargs']) & {'tokenize', 'return_dict', 'add_generation_prompt', 'tools', 'enable_thinking'}:
        raise ValueError('template kwargs cannot override native serialization contract')
    if cfg.get('tensor_parallel_size', 1) != 1:
        raise ValueError('TP=1 required')
    if any(cfg.get(k, repo) != repo for k in ('variant', 'variant_id')):
        raise ValueError('nonthinking pinned variant required')
    if cfg.get('writer_max_new_tokens', 256) != 256:
        raise ValueError('frozen writer budget required')
    return dict(cfg)


def _check_versions():
    for name, version in VERSIONS.items():
        if metadata.version(name).split('+', 1)[0] != version:
            raise RuntimeError('pinned dependency version required: ' + name)


def load(*, model_short, snapshot_path, cfg_path, cfg_sha256, snapshot_config_sha256):
    """Load an already staged LOCAL snapshot and standalone owner cfg JSON.

    This is the only heavyweight entrypoint. The SHA verifies config bytes, not
    checkpoint shard provenance; the caller must authenticate the entire snapshot.
    No cache attachment, remote IDs, private plan envelope, or implicit downloads.
    """
    cfg = validate_cfg(checked_json(cfg_path, cfg_sha256), model_short)
    snapshot = Path(snapshot_path).expanduser().resolve(strict=True)
    if not snapshot.is_dir():
        raise ValueError('local snapshot directory required')
    checkpoint = checked_json(snapshot / 'config.json', snapshot_config_sha256)
    _, _, kind, gpus = PROFILES[model_short]
    qc = checkpoint.get('quantization_config', {})
    if checkpoint.get('model_type') != kind or qc.get('quant_method') != 'fp8':
        raise ValueError('original pinned FP8 checkpoint configuration required')
    activate_legacy()
    _check_versions()
    import torch
    import transformers
    if torch.cuda.device_count() != gpus or any('H100' not in torch.cuda.get_device_name(i) for i in range(gpus)):
        raise ValueError('original H100 topology required')
    native = import_module('spectral_security.p1.stage2_generation')
    from .helpers.native_bindings_v2 import bind
    from .helpers.native_prefixes import build
    from .helpers.native_spans import spans_for
    # Separate generation and closed-assistant-turn serializers are essential.
    tok = transformers.MistralCommonBackend.from_pretrained(str(snapshot), local_files_only=True)
    closed = transformers.MistralCommonBackend.from_pretrained(
        str(snapshot), local_files_only=True, mode='finetuning')
    identity = dict(model=cfg['repo'], revision=cfg['revision'], source_commit=SOURCE_COMMIT,
                    profile_sha256=sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
                    native_action_sha256=sha256(inspect.getsource(native._run_states).encode()).hexdigest())
    adapter, normalized = bind(tok, cfg, identity=identity, turn_tokenizer=closed)
    config = transformers.AutoConfig.from_pretrained(str(snapshot), local_files_only=True)
    qconf = transformers.FineGrainedFP8Config.from_dict(dict(qc, dequantize=True))
    if not qconf.dequantize:
        raise ValueError('FP8 expansion required')
    cls = (transformers.Mistral3ForConditionalGeneration if model_short == 'Dev'
           else transformers.AutoModelForCausalLM)
    placement = {'': 'cuda:0'} if model_short == 'Dev' else device_map_for(config.num_hidden_layers, 4)
    model = cls.from_pretrained(str(snapshot), local_files_only=True, dtype=torch.bfloat16,
                               device_map=placement, attn_implementation='sdpa', quantization_config=qconf)
    model.requires_grad_(False)
    model.eval()
    if any(p.dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.uint8, torch.int8)
           or p.device.type != 'cuda' for p in model.parameters()):
        raise ValueError('quantized parameter storage or offload remains')
    # Preserve producer's stricter Dev2 all-floating-weights-BF16 check.
    if model_short == 'Dev2' and any(p.is_floating_point() and p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError('changed accepted Dev2 BF16 precision')
    if model_short == 'Dev':
        from .layout import resolve_layout
        layout = resolve_layout(model, tp_size=1)
    else:
        blocks = model.model.layers
        layout = SimpleNamespace(o_proj=[b.self_attn.o_proj for b in blocks],
                                 query_heads=[config.num_attention_heads] * len(blocks),
                                 head_dims=[getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)] * len(blocks))
    precision = dict(execution_dtype='bfloat16', weights_expanded_from='FP8',
                     original_prequantization_weights_recovered=False, gpu_count=gpus,
                     tensor_parallel_size=1,
                     parameter_dtypes=dict(Counter(str(p.dtype) for p in model.parameters())))

    def build_prefix(task_id, arm, decision='D2'):
        return build(adapter=adapter, cfg=normalized, task_id=task_id, arm=arm, decision=decision)

    def build_pair(task_id, arm):
        item = build_prefix(task_id, arm)
        span = spans_for(item, adapter)['task']
        if span != list(range(span[0], span[-1] + 1)):
            raise ValueError('noncontiguous task span')
        item['spans'] = {'task': (span[0], span[-1] + 1)}
        return item

    return SimpleNamespace(model=model, layout=layout, cfg=cfg, identity=identity,
                           precision=precision, adapter=adapter, build_prefix=build_prefix,
                           build_pair=build_pair)
