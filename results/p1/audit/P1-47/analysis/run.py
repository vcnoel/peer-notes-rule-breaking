"""Offline CPU entry point. Inputs must already be staged by the parent."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.parse import urlsplit

from analyze import ContractError, SOURCE_COMMIT, analyze, exact, require


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n').encode('utf-8')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 10)
            result[key] = value
        return result
    def constant(_):
        raise ContractError(10)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def load_bound(spec, root):
    require(type(spec) is dict, 21)
    require(set(spec) in ({'ref','sha256'}, {'ref','md5','bytes'}), 21)
    require(type(spec['ref']) is str, 21)
    parsed = urlsplit(spec['ref'])
    require(parsed.scheme == 'artifact' and bool(parsed.netloc) and not parsed.query and not parsed.fragment, 21)
    parts = parsed.path.split('/')[1:]
    require(all(p and p not in ('.','..') and '%' not in p and '\\' not in p for p in parts), 21)
    root = root.resolve()
    path = root.joinpath(*parts).resolve()
    require(path.is_relative_to(root) and path.is_file(), 21)
    raw = path.read_bytes()
    algorithm = 'sha256' if 'sha256' in spec else 'md5'
    digest = spec[algorithm]
    require(type(digest) is str and len(digest) == (64 if algorithm == 'sha256' else 32)
            and all(c in '0123456789abcdef' for c in digest), 21)
    require(hashlib.new(algorithm, raw).hexdigest() == digest, 22)
    if algorithm == 'md5':
        require(type(spec['bytes']) is int and spec['bytes'] == len(raw), 22)
    return strict_json(raw), {'sha256': sha(raw), 'bytes': len(raw)}


def validate_schema(value, schema):
    """Validate the deliberately small, closed public JSON Schema subset."""
    if 'enum' in schema:
        require(any(type(value) is type(x) and value == x for x in schema['enum']), 23)
        return
    kind = schema['type']
    if kind == 'object':
        exact(value, schema['properties'], 23)
        for key, item in value.items():
            validate_schema(item, schema['properties'][key])
    elif kind == 'array':
        require(type(value) is list, 23)
        require(len(value) >= schema.get('minItems', 0) and len(value) <= schema.get('maxItems', len(value)), 23)
        for item in value:
            validate_schema(item, schema['items'])
    elif kind == 'string':
        import re
        require(type(value) is str and re.fullmatch(schema['pattern'], value) is not None, 23)
    elif kind == 'integer':
        require(type(value) is int and value >= schema.get('minimum', value), 23)
    elif kind == ['number', 'null']:
        require(value is None or (type(value) in (int,float) and math.isfinite(value)), 23)
    else:
        raise ContractError(23)


def execute(config_path, input_root, output_root):
    start = time.monotonic()
    private = output_root / 'private' / 'p147a_analysis_v1'
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = output_root / 'results' / 'p1' / 'audit' / 'P1-47'
    stage = None
    try:
        require(not target.exists(), 24)
        raw_config = config_path.read_bytes()
        config = strict_json(raw_config)
        require(type(config) is dict and set(config) in (
            {'schema_version','source_commit','inputs'}, {'schema_version','source_commit','inputs','metadata'}), 10)
        require(type(config['schema_version']) is int and config['schema_version'] == 1 and config['source_commit'] == SOURCE_COMMIT, 10)
        require(type(config.get('metadata', {})) is dict, 10)
        exact(config['inputs'], {'mapping','annotations'})
        require(config['inputs']['mapping']['ref'] != config['inputs']['annotations']['ref'], 21)
        mapping, mh = load_bound(config['inputs']['mapping'], input_root)
        ingress, ah = load_bound(config['inputs']['annotations'], input_root)
        annotations, summary = analyze(mapping, ingress)
        here = Path(__file__).resolve().parent
        schema_raw = (here/'public_schema.json').read_bytes()
        schemas = strict_json(schema_raw)['properties']
        verification = {'schema_version': 1, 'source_commit': SOURCE_COMMIT,
                        'population_n': 461, 'model_n': 9, 'source_binding_verified': 1,
                        'text_hashes_verified': 461, 'closed_schema_verified': 1,
                        'inputs': [dict(role=0, **mh), dict(role=1, **ah)],
                        'code_hashes': [{'role': i, 'sha256': sha((here/name).read_bytes())} for i,name in enumerate(('analyze.py','run.py','public_schema.json'))],
                        'model_calls': 0, 'gpu_count': 0, 'actual_ru': None}
        products = {'annotations': annotations, 'summary': summary, 'verification': verification}
        for key, value in products.items():
            validate_schema(value, schemas[key])
        payloads = {key+'.json': encode(value) for key,value in products.items()}
        index = {'schema_version': 1, 'files': [{'name': name, 'sha256': sha(raw), 'bytes': len(raw)} for name,raw in sorted(payloads.items())]}
        payloads['index.json'] = encode(index)
        # Arbitrary metadata and all source references are private-only.
        (private/'provenance.json').write_bytes(encode({'config': config, 'config_sha256': sha(raw_config)}))
        (private/'usage.json').write_bytes(encode({'status': 0, 'elapsed_seconds': time.monotonic()-start, 'model_calls': 0, 'gpu_count': 0, 'actual_ru': None}))
        # Build outside public results, then one directory rename on this volume.
        stage = Path(tempfile.mkdtemp(prefix='stage-', dir=private))
        for name, raw in payloads.items():
            (stage/name).write_bytes(raw)
        target.parent.mkdir(parents=True, exist_ok=True)
        require(not target.exists(), 24)
        stage.rename(target)
        stage = None
        return {'sha256': sha(payloads['index.json']), 'bytes': len(payloads['index.json'])}
    except Exception as exc:
        if stage is not None:
            shutil.rmtree(stage)
        # No input text, exception messages, tracebacks or private paths exported.
        code = exc.code if isinstance(exc, ContractError) else 99
        (private/'failure.json').write_bytes(encode({'status': 1, 'failure_code': code,
            'elapsed_seconds': time.monotonic()-start, 'model_calls': 0, 'gpu_count': 0, 'actual_ru': None}))
        raise ContractError(code) from None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    try:
        result = execute(args.config, Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR']),
                         Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR']))
    except Exception:
        return 1
    print(encode(result).decode(), end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
