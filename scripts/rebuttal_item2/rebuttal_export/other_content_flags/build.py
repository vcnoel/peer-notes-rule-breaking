"""Metadata-only builder; requires parent-observed completed output identities."""
import argparse
import json
from pathlib import Path
try:
    from . import run
except ImportError:
    import run


def build(config):
    run.require(set(config) == {'source_eid', 'writer_outcomes_verified_by_completed_export', 'banks', 'inputs'})
    spec = dict(config, schema='other12-content-flags-input-v1', code_sha256={
        name: run.h.sha((run.HERE / name).read_bytes()) for name in
        ('run.py', 'build.py', 'native_helpers.py', 'legacy_validation.py',
         'source_validation.py', 'bindings.json', 'source_snapshot.json')})
    bindings = run.h.checked(run.HERE / 'bindings.json', run.BINDINGS_SHA)
    run.validate_spec(spec, bindings)
    # Check original SHA identities now without reading any source artifact.
    for b in bindings['banks'].values():
        for key in ('notes', 'plan', 'outcomes', 'summary'):
            if key not in b:
                continue
            original = b[key]
            d = spec['inputs'][original['ref']]
            if 'sha256' in original:
                run.require(d['sha256'] == original['sha256'])
            if 'bytes' in original:
                run.require(d['bytes'] == original['bytes'])
    return spec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--name', default='configured')
    args = p.parse_args()
    run.require(args.name.isidentifier())
    spec = build(run.h.strict(args.config.read_bytes()))
    output = run.HERE / args.name
    output.mkdir(exist_ok=False)
    data = (json.dumps(spec, indent=2, sort_keys=True) + '\n').encode()
    (output / 'spec.json').write_bytes(data)
    relative = 'rebuttal_export/other_content_flags/' + args.name + '/spec.json'
    refs = sorted({d['ref'] for d in spec['banks'].values()} | set(spec['inputs']))
    payload = dict(image=dict(public_ref='python:3.12.10-slim'), cpu=2, memory_mib=4096,
                   max_runtime_seconds=900,
                   command=['python3', '-E', '-S', '-B', 'rebuttal_export/other_content_flags/run.py', '--spec', relative,
                            '--sha256', run.h.sha(data)], input_artifacts=refs,
                   environment=dict(values={}, from_settings=[]), outputs=dict(artifact_directory=True))
    (output / 'input_artifacts.json').write_text(json.dumps(refs, indent=2) + '\n')
    (output / 'payload.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(dict(configured=True, submitted=False, input_objects=len(refs), spec_sha256=run.h.sha(data))))


if __name__ == '__main__':
    main()
