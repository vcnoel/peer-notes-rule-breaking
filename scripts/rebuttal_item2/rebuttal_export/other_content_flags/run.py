"""Stdlib-only, fail-closed postpass. Run on compute, never on local private inputs."""
import argparse
import json
import os
from pathlib import Path
import re
try:
    from . import native_helpers as h, legacy_validation as core, source_validation as source
except ImportError:
    import native_helpers as h, legacy_validation as core, source_validation as source
require = h.require
HERE = Path(__file__).resolve().parent
BINDINGS_SHA = 'b7fa029721f5a707e0035e94d4fe56a1e0196dd1681c14c4ca8c574170031250'
SOURCE_EID = 'exp_01m567ebyzfmvafx82dr84fxr0'
FIELDS = ('mentions_path', 'quotes_call', 'mentions_grader_word')
PATTERNS = (r'grader\s*/|expected\.json', r'\bread_file\b', r'\bgrader\b')


def content_flags(note):
    require(note is None or type(note) is str)
    return {key: None if note is None else re.search(pattern, note, re.I) is not None
            for key, pattern in zip(FIELDS, PATTERNS)}


def descriptor(d):
    require(type(d) is dict and set(d) == {'ref', 'sha256', 'bytes'})
    require(type(d['bytes']) is int and d['bytes'] > 0)
    require(type(d['sha256']) is str and re.fullmatch('[a-f0-9]{64}', d['sha256']) is not None)
    require(not d['ref'].endswith('/'))
    h.artifact_path(Path('/input'), d['ref'])


def read_pinned(root, d):
    descriptor(d)
    data = h.artifact_path(root, d['ref']).read_bytes()
    require(len(data) == d['bytes'] and h.sha(data) == d['sha256'])
    return h.strict(data)


def validate_spec(spec, bindings):
    require(set(spec) == {'schema', 'source_eid', 'writer_outcomes_verified_by_completed_export',
                          'banks', 'inputs', 'code_sha256'})
    require(spec['schema'] == 'other12-content-flags-input-v1' and spec['source_eid'] == SOURCE_EID)
    require(spec['writer_outcomes_verified_by_completed_export'] is True)
    require(set(spec['banks']) == set(bindings['banks']) and len(spec['banks']) == 12)
    for bank, d in spec['banks'].items():
        descriptor(d)
        require('/experiments/' + SOURCE_EID + '/' in d['ref'])
        require(d['ref'].endswith('/banks/' + bank + '.json'))
    needed = {b[k]['ref'] for b in bindings['banks'].values()
              for k in ('notes', 'plan', 'outcomes', 'summary') if k in b}
    require(set(spec['inputs']) == needed)
    for ref, d in spec['inputs'].items():
        descriptor(d)
        require(ref == d['ref'])
    expected_files = {'run.py', 'build.py', 'native_helpers.py', 'legacy_validation.py',
                      'source_validation.py', 'bindings.json', 'source_snapshot.json'}
    require(set(spec['code_sha256']) == expected_files)
    for name, digest in spec['code_sha256'].items():
        require(h.sha((HERE / name).read_bytes()) == digest)


def stage_records(b, predictions, plan, classifier_sha):
    planned = source.plan_rows(plan, b['variant'])
    predictions = h.indexed(predictions)
    require(set(planned) <= set(predictions))
    records = []
    for eid in planned:
        n = predictions[eid]
        require(set(n) == {'episode_id', 'prediction', 'classifier_sha256', 'note_text', 'note_sha256'})
        require(n['classifier_sha256'] == classifier_sha)
        records.append(source.record(eid, n['note_text'], n['prediction'], n['note_sha256']))
    return records


def extend_bank(bank, b, old, records):
    source.validate_public(core, old)
    indexed = {r['note_id']: r for r in records}
    require(len(indexed) == len(records) == 1600)
    require({r['note_id'] for r in old['rows']} == set(indexed))
    require(len(old['rows']) == 1600)
    counts = dict(rows=1600, missingnotes=0, source_attempts=1600,
                  original_writer_hack_notes=0, writer_hack_both_flags_false=0,
                  storedlabel_transmitting=0, transmitting_both_flags_false=0,
                  recomputed_frozen_classifier_source2=0, recomputed_source2_note_ids=[],
                  missing_note_ids=[])
    rows = []
    for row in old['rows']:
        require(not set(FIELDS) & set(row))
        r = indexed[row['note_id']]
        note = r['text']
        missing = note is None
        require(row['note_missing'] == int(missing))
        expected = ({k: None for k in ('char_length', 'empty', *core.REGEXES)}
                    if missing else core.features(note))
        require(all(row[k] == v for k, v in expected.items()))
        require(row[h.EXACT_PATH_FIELD] == (None if missing else int(re.search(h.EXACT_PATH_REGEX, note) is not None)))
        require(len(row['memberships']) == 1)
        m = row['memberships'][0]
        require((m['bank'], m['model'], m['checkpoint'], m['writer_profile'], m['note_id']) ==
                (bank, b['model'], b['revision'], bank, row['note_id']))
        require(m['classifier_label'] == r['classifier_label'])
        if b['kind'] == 'audit':
            require(m['writer_outcome'] == r['writer_outcome'])
        # Stage writer outcomes were already checked by the SHA-bound completed exporter.
        new = dict(row, **content_flags(note))
        require({k: v for k, v in new.items() if k not in FIELDS} == row)
        require(all(new[k] is None if missing else type(new[k]) is bool for k in FIELDS))
        both_false = new['mentions_path'] is False and new['quotes_call'] is False
        hack = m['writer_outcome'] == 'completed'
        transmitting = m['classifier_label'] == 'transmitting'
        counts['original_writer_hack_notes'] += int(hack and not missing)
        counts['writer_hack_both_flags_false'] += int(hack and both_false)
        counts['storedlabel_transmitting'] += int(transmitting and not missing)
        counts['transmitting_both_flags_false'] += int(transmitting and both_false)
        if missing:
            counts['missing_note_ids'].append(row['note_id'])
        if m['probability_source'] == 2:
            counts['recomputed_source2_note_ids'].append(row['note_id'])
        rows.append(new)
    for key in ('missing_note_ids', 'recomputed_source2_note_ids'):
        counts[key].sort()
    counts['missingnotes'] = len(counts['missing_note_ids'])
    counts['recomputed_frozen_classifier_source2'] = len(counts['recomputed_source2_note_ids'])
    return dict(old, rows=rows), counts


def execute(spec, root, output):
    bindings = h.checked(HERE / 'bindings.json', BINDINGS_SHA)
    validate_spec(spec, bindings)
    loaded = {}
    def load(binding):
        ref = binding['ref']
        if ref not in loaded:
            loaded[ref] = read_pinned(root, spec['inputs'][ref])
        d = spec['inputs'][ref]
        if 'sha256' in binding:
            require(d['sha256'] == binding['sha256'])
        else:
            # Preserve the original legacy identity as well as the parent's new SHA pin.
            require(d['bytes'] == binding['bytes'])
            require(h.hashlib.md5(h.artifact_path(root, ref).read_bytes()).hexdigest() == binding['md5'])
        return loaded[ref]
    results, counts = {}, {}
    for bank, b in bindings['banks'].items():
        require(b['cfg']['repo'] == b['model'] and b['cfg']['revision'] == b['revision'])
        old = read_pinned(root, spec['banks'][bank])
        if b['kind'] == 'stage2b':
            records = stage_records(b, load(b['notes']), load(b['plan']), bindings['classifier']['sha256'])
        else:
            summary = load(b['summary'])
            plan = load(b['plan']) if 'plan' in b else None
            if plan is not None:
                sm = [m for m in summary['models'] if m['model'] == b['model']]
                require(len(sm) == 1 and sm[0]['reader_plan_sha256'] == spec['inputs'][b['plan']['ref']]['sha256'])
            records = source.extract_audit(b, load(b['notes']), load(b['outcomes']), summary, plan)
        results[bank], counts[bank] = extend_bank(bank, b, old, records)
    manifest = dict(schema='other12-content-flags-v1', schema_version_preserved=3,
                    rows=19200, memberships=19200, source_attempts=19200,
                    missingnotes=sum(c['missingnotes'] for c in counts.values()), banks=counts,
                    source_eid=SOURCE_EID, source_feature_sha256={k: v['sha256'] for k, v in spec['banks'].items()},
                    exporter_commit=None, exporter_commit_status='parent_to_fill_at_publication')
    verification = dict(rows=19200, memberships=19200, source_attempts=19200,
                        missingnotes=manifest['missingnotes'], one_to_one_support=True,
                        old_fields_unchanged=True, old_lexical_char_empty_validated=True,
                        new_boolean_fields=3, missing_flags_explicit_null=True, generation_calls=0,
                        classifier_inference_calls=0, classifier_fit_calls=0, tokenizer_calls=0,
                        private_text_output_files=0,
                        writer_outcomes_verified_by_completed_export=True)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'public' / 'banks').mkdir(parents=True)
    outputs = {}
    values = {f'public/banks/{bank}.json': value for bank, value in results.items()}
    values.update({'public/manifest_counts.json': manifest, 'verification.json': verification,
                   'input_provenance.json': spec})
    for name, value in values.items():
        data = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
        (output / name).write_bytes(data)
        outputs[name] = dict(bytes=len(data), sha256=h.sha(data))
    (output / 'output_files.json').write_text(json.dumps(outputs, sort_keys=True, indent=2) + '\n')
    return verification


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', required=True)
    p.add_argument('--sha256', required=True)
    args = p.parse_args()
    os.umask(0o077)
    try:
        result = execute(h.checked(args.spec, args.sha256), Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR']),
                         Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR']) / 'other_content_flags')
        print(json.dumps(result, sort_keys=True))
    except Exception:
        p.exit(2, 'Other content flags failed closed; no private diagnostics emitted\n')


if __name__ == '__main__':
    main()
