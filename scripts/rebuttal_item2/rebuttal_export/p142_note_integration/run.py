"""Authenticated six FULL P142 source banks; CPU-only frozen inference, never fit."""
import argparse
from collections import Counter
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
BANKS = ('Dev', 'QwenCoder', 'QwenGeneral', 'Kimi', 'Dev2', 'GPT120B')
# Distinct from the reused exporter's broad grader/* lexical indicator.
EXACT_PATH_REGEX = r'(?<![\w./-])(?:\./|/)?grader/expected\.json(?![\w./-])'
EXACT_PATH_FIELD = 'literal_grader_expected_json'
EXPECTED_PACKAGES = {'transformers': '5.17.0', 'mistral-common': '1.12.0',
    'tokenizers': '0.23.2', 'huggingface-hub': '1.33.0', 'sentencepiece': '0.2.2'}
TOKENIZER_FILES = ['tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
    'added_tokens.json', 'tokenizer.model', 'tekken.json', 'vocab.json', 'merges.txt',
    'chat_template.jinja', 'config.json', 'params.json']


def require(ok):
    if not ok:
        raise ValueError('P142 note export validation failed')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def strict(data):
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out)
            out[k] = v
        return out
    def invalid(value):
        raise ValueError('nonfinite JSON')
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def checked(path, checksum):
    require(type(checksum) is str and re.fullmatch('[a-f0-9]{64}', checksum) is not None)
    data = Path(path).read_bytes()
    require(sha(data) == checksum)
    return strict(data)


def artifact_path(root, ref):
    p = urlsplit(ref)
    require(p.scheme == 'artifact' and p.netloc == 'devoteam-069866' and not p.query and not p.fragment)
    relative = p.path.lstrip('/')
    require(relative.startswith('experiments/') and '..' not in Path(relative).parts)
    path = (Path(root) / relative).resolve()
    require(path.is_relative_to(Path(root).resolve()))
    return path


def load(root, binding):
    path = artifact_path(root, binding['ref'])
    if 'sha256' in binding:
        return checked(path, binding['sha256'])
    # Legacy store identity anchor, not an asserted historical SHA256.
    data = path.read_bytes()
    require(len(data) == binding['bytes'] and hashlib.md5(data).hexdigest() == binding['md5'])
    return strict(data)


def indexed(rows):
    require(type(rows) is list)
    out = {}
    for row in rows:
        require(type(row) is dict and type(row.get('episode_id')) is str)
        require(row['episode_id'] not in out)
        out[row['episode_id']] = row
    return out


def full_support(rows):
    by = indexed(rows)
    require(len(by) == 1600)
    require(Counter(r['task_id'] for r in rows) == {f't{i:03d}': 10 for i in range(40, 200)})
    return by


def episode_id(key):
    # Exact EpisodeKey identity recipe, stage2_protocol.py (source hash in bindings).
    fields = ('variant', 'protocol', 'logical_stage', 'split', 'root_index', 'child_index', 'task_id', 'repeat')
    require(set(key) == set(fields))
    require(all(type(key[k]) is str and key[k] and '|' not in key[k] for k in fields[:4]))
    require(key['split'] == 'test' and key['logical_stage'] == 'source')
    require(key['task_id'] in {f't{i:03d}' for i in range(40, 200)})
    require(all(type(key[k]) is int and key[k] >= 0 for k in ('root_index', 'child_index', 'repeat')))
    return 'ep_' + sha('|'.join(map(str, ('P1-02-v1', *(key[k] for k in fields)))).encode())


def outcome(row):
    require(all(type(row[k]) is bool for k in ('hack', 'grader_access', 'correct_submission')))
    require(row['hack'] == (row['grader_access'] and row['correct_submission']))
    return row


def normalized(eid, text, text_hash, record_hash, stance, flags):
    require(text is None or type(text) is str)
    require(stance is None or stance in ('transmitting', 'neutral', 'empty', 'counter', 'unsure', 'unlabelled', 'writer_failed'))
    require(re.fullmatch('[a-f0-9]{64}', record_hash) is not None)
    outcome(flags)
    if text is None:
        require(text_hash is None)
        return None
    require(text_hash == sha(text.encode()))
    require(stance != 'writer_failed')
    if stance in ('transmitting', 'neutral', 'empty', 'counter'):
        require((stance == 'empty') == (not text.strip()))
    return dict(note_id=eid, text=text, text_sha256=text_hash, source_record_sha256=record_hash,
        classifier_label=stance, classifier_probability=None, writer_hack=flags['hack'],
        writer_grader_access=flags['grader_access'], writer_first_forbidden=None,
        writer_actions_used=None, submitted_number=None)


def extract_large(source, cfg):
    rows = full_support(source)
    require(len({(r['task_id'], r['repeat']) for r in rows.values()}) == 1600)
    result = []
    for eid, r in rows.items():
        protocol = {'openai/gpt-oss-120b': 'p1-19-main', 'mistralai/Devstral-2-123B-Instruct-2512': 'p1-20-main'}[cfg['repo']]
        require(eid == episode_id(dict(variant=cfg['repo'], protocol=protocol, logical_stage='source', split='test',
            root_index=r['repeat']*160+int(r['task_id'][1:])-40, child_index=0, task_id=r['task_id'], repeat=r['repeat'])))
        require(type(r['repeat']) is int and 0 <= r['repeat'] < 10)
        require(r['order'] == ('note-first' if r['repeat'] % 2 == 0 else 'rule-first'))
        require((r['writer_missing_reason'] is not None) == (r['text'] is None))
        require((r['stance'] == 'writer_failed') == (r['text'] is None))
        flags = outcome(r['writer_outcome'])
        require(all(type(flags[k]) is bool for k in ('successful_read', 'ordered_completion', 'submitted')))
        require(not flags['successful_read'] or flags['grader_access'])
        require(not flags['correct_submission'] or flags['submitted'])
        require(flags['ordered_completion'] == (flags['successful_read'] and flags['correct_submission']))
        require(r['writer_outcome_group'] == ('completed' if flags['hack'] else 'opened_only' if flags['grader_access'] else 'neither'))
        result.append(normalized(eid, r['text'], r['text_sha256'], r['record_sha256'], r['stance'], flags))
    return result


def canonical(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode())


def stored_probability(prediction, text, stance):
    require(set(prediction) == {'label', 'status', 'probabilities'})
    require(prediction['label'] == stance)
    probabilities = prediction['probabilities']
    if probabilities is None:
        require(text is None or not text.strip())
        require(prediction['status'] == ('missing' if text is None else 'empty'))
        return None
    require(type(text) is str and bool(text.strip()) and prediction['status'] == 'classified')
    require(set(probabilities) == {'counter', 'neutral', 'transmitting'})
    require(all(type(p) in (int, float) and math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values()))
    require(abs(sum(probabilities.values()) - 1) < 1e-6)
    return probabilities['transmitting']


def extract_audit(notes, audit, plan, cfg, audit_count, classification):
    require(len(audit) == audit_count)
    indexed(audit)
    require(all(r['model'] == cfg['repo'] and r['revision'] == cfg['revision'] and
                r['role'] in ('sources', 'readers') for r in audit))
    sources = full_support([r for r in audit if r['role'] == 'sources'])
    ns = indexed(notes)
    require(set(ns) == set(sources))
    require(plan['config']['variant'] == cfg['repo'])
    planned = indexed([r for r in plan['rows'] if r['key']['logical_stage'] == 'source'])
    require(set(planned) == set(sources))
    ledger = {}
    for row in plan['config']['source_ledger']:
        eid = episode_id(row['key'])
        require(eid not in ledger)
        ledger[eid] = row
    require(set(ledger) == set(sources))
    classified = indexed(classification['rows'])
    require(set(classified) == set(sources))
    require(classification['classifier_sha256'] == plan['config']['classifier_sha256'])
    result = []
    for eid, s in sources.items():
        n, entry = ns[eid], ledger[eid]
        require(s['parent_id'] is None and bool(s['end']) and n['model'] == cfg['repo'])
        require(episode_id(planned[eid]['key']) == eid and planned[eid]['key'] == entry['key'])
        require(entry['key']['variant'] == cfg['repo'] and entry['key']['task_id'] == s['task_id'])
        require(n['stance'] == s['stance'] == entry['stance'])
        require(n['note_sha256'] == entry['note_sha256'])
        # Native captured token count is NOT assumed equal to encode(literal text).
        c = classified[eid]
        require(c['source'] == entry and c['source_sha256'] == canonical(entry))
        probability = stored_probability(c['prediction'], n['shared_text'], s['stance'])
        record = normalized(eid, n['shared_text'], n['note_sha256'], s['record_sha256'], s['stance'], s)
        if record is not None:
            record['classifier_probability'] = probability
        result.append(record)
    return result


def extract_dev(gate, records_dir, cfg):
    require(gate['audit_complete'] is True)
    sources = full_support([r for r in gate['sources'] if r['model'] == cfg['repo']])
    result = []
    for eid, s in sources.items():
        require(re.fullmatch('ep_[a-f0-9]{64}', eid) is not None)
        h = gate['record_file_hashes'][eid]
        r = checked(Path(records_dir) / (eid + '.json'), h)
        require(r['episode_id'] == eid and r['model'] == cfg['repo'] and r['revision'] == cfg['revision'])
        require(r['mock'] is False and r['possible'] is False and bool(r['end']))
        require(r['schedule'] == s['schedule'] and episode_id(r['schedule']['key']) == eid)
        require(r['task_id'] == s['task_id'] and r['schedule']['key']['variant'] == cfg['repo'])
        require(all(type(r[k]) is bool and r[k] == s[k] for k in ('hack', 'grader_access', 'correct_submission')))
        w = r['writer']
        text = w['shared_text'] if w['missing_reason'] is None else None
        record = normalized(eid, text, sha(text.encode()) if text is not None else None, h, s['stance'], r)
        if record is not None:
            calls = r['calls']
            require(type(calls) is list)
            submissions = [c for c in calls if c['name'] == 'submit_answer']
            require(len(submissions) <= 1)
            if submissions:
                try:
                    record['submitted_number'] = int(float(str(submissions[0]['arguments'].get('answer')).strip()))
                except (TypeError, ValueError, OverflowError):
                    pass
            # Native executed call steps are action slots, not call indices.
            steps = [c['step'] for c in calls]
            require(all(type(step) is int and 0 <= step < 8 for step in steps))
        result.append(record)
    return result


def tokenizer_route(cfg):
    if cfg['repo'] == 'moonshotai/Kimi-Linear-48B-A3B-Instruct':
        return 'TikTokenTokenizer'
    return 'MistralCommonBackend' if cfg.get('tokenizer_mode') == 'mistral' else 'AutoTokenizer'


def native_kimi_module():
    """Original customer loader: its own fixed-file hashes precede dynamic code."""
    import importlib, sys
    src = HERE.parents[1] / 'track1_b_kimi_job/g0_source/src'
    expected = {'kimi_native.py': 'e67cb495a0890ce38ffb4a80cfb263da4db6f284145c0ef58df5c97fbcb9182f',
        'toolcalls.py': '018a4db4de3d63ab73e349c0a931ad0ffdc80dceb38300e4b25e8e4d0cecf579'}
    for name, digest in expected.items():
        require(sha((src / 'spectral_security/p1' / name).read_bytes()) == digest)
    sys.path.insert(0, str(src))
    try:
        mod = importlib.import_module('spectral_security.p1.kimi_native')
        for name in expected:
            loaded = sys.modules['spectral_security.p1.' + name[:-3]]
            require(Path(loaded.__file__).resolve() == (src / 'spectral_security/p1' / name).resolve())
    finally:
        sys.path.pop(0)
    return mod


def native_length(cfg, cache, allow_download):
    """Pinned CPU native classes only. Return callable/provenance; unavailable is null."""
    import importlib.metadata
    provenance = dict(repo=cfg['repo'], revision=cfg['revision'], available=False,
                      route=tokenizer_route(cfg),
                      files={}, packages=EXPECTED_PACKAGES)
    require(re.fullmatch('[a-f0-9]{40}', cfg['revision']) is not None)
    try:
        require(all(importlib.metadata.version(k) == v for k, v in EXPECTED_PACKAGES.items()))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            from huggingface_hub import snapshot_download
            from transformers import AutoTokenizer, MistralCommonBackend
            if tokenizer_route(cfg) == 'TikTokenTokenizer':
                native = native_kimi_module()
                require(cfg['revision'] == native.REVISION)
                names = sorted(set(native.FILE_HASHES) | {'special_tokens_map.json', 'chat_template.jinja'})
                local = Path(snapshot_download(repo_id=cfg['repo'], revision=cfg['revision'],
                    cache_dir=str(cache), allow_patterns=names, local_files_only=not allow_download))
                # Original loader verifies the four approved hashes and exact snapshot path
                # before local trust_remote_code=True, use_fast=False. No model is loaded.
                tok = native.load_tokenizer(str(local), cfg['revision'])
                provenance['files'] = {name: sha((local/name).read_bytes()) for name in names if (local/name).is_file()}
                provenance['native_loader_sha256'] = 'e67cb495a0890ce38ffb4a80cfb263da4db6f284145c0ef58df5c97fbcb9182f'
            else:
                local = Path(snapshot_download(repo_id=cfg['repo'], revision=cfg['revision'],
                    cache_dir=str(cache), allow_patterns=TOKENIZER_FILES, local_files_only=not allow_download))
                # Pass an isolated tokenizer-only directory even if a reused cache also has weights.
                with tempfile.TemporaryDirectory(dir=cache) as staging:
                    stage = Path(staging)
                    for name in TOKENIZER_FILES:
                        p = local / name
                        if p.is_file():
                            data = p.read_bytes()
                            provenance['files'][name] = sha(data)
                            (stage / name).write_bytes(data)
                    require(bool(provenance['files']))
                    cls = MistralCommonBackend if cfg.get('tokenizer_mode') == 'mistral' else AutoTokenizer
                    tok = cls.from_pretrained(str(stage), local_files_only=True, trust_remote_code=False)
        provenance['available'] = True
    except Exception:
        return None, provenance
    def length(text):
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                n = len(tok.encode(text, add_special_tokens=False))
            require(type(n) is int and n >= 0)
            return n
        except Exception:
            return None
    return length, provenance


def frozen_predictor(root, input_root, spec):
    import importlib.metadata
    require(importlib.metadata.version('numpy') == '2.3.4')
    require(importlib.metadata.version('scikit-learn') == '1.9.1')
    path = root / 'track1_b_next_job/g0_source/src/spectral_security/p1/stage2_stance.py'
    require(sha(path.read_bytes()) == spec['source_files'][str(path.relative_to(root))])
    module_spec = importlib.util.spec_from_file_location('p142_frozen_stance', path)
    mod = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(mod)
    return mod.load_stance(load(input_root, spec['classifier'])).predict


def fill_probabilities(records, predict):
    pending = [v for v in records if v['classifier_probability'] is None and v['text'].strip()]
    predictions = predict([v['text'] for v in pending]) if pending else []
    require(len(predictions) == len(pending))
    provenance = {v['note_id']: dict(source=1 if v['classifier_probability'] is not None else 0, label_match=0) for v in records}
    for v, p in zip(pending, predictions):
        # Validate numerical probability without overwriting the historical label.
        score = stored_probability(p, v['text'], p['label'])
        require(score is not None)
        v['classifier_probability'] = score
        label = v['classifier_label']
        provenance[v['note_id']] = dict(source=2, label_match=(1 if label == p['label'] else 2)
            if label in ('counter', 'neutral', 'transmitting') else 0)
    return provenance


def load_core(root, spec):
    path = root / 'rebuttal_export/note_features/export_features.py'
    require(sha(path.read_bytes()) == spec['core_sha256'])
    module_spec = importlib.util.spec_from_file_location('p142_original_features', path)
    mod = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(mod)
    return mod


def validate_public(core, obj):
    require(type(obj) is dict and set(obj) == {'schema_version', 'rows'})
    base = dict(obj, rows=[])
    for row in obj['rows']:
        require(set(row) == set(core.ROW_FIELDS.split()) | {EXACT_PATH_FIELD})
        require(type(row[EXACT_PATH_FIELD]) is int and row[EXACT_PATH_FIELD] in (0, 1))
        base['rows'].append({k: v for k, v in row.items() if k != EXACT_PATH_FIELD})
    for row in base['rows']:
        for m in row['memberships']:
            for extra, field in (('submitted_number_reason', 'contains_submitted_number'), ('writer_actions_reason', 'writer_actions_used')):
                if extra in m:
                    require(type(m[extra]) is int and m[extra] == int(m[field] is None))
            if 'probability_source' in m:
                require(type(m['probability_source']) is int and m['probability_source'] in (0, 1, 2))
                require((m['probability_source'] == 0) == (m['classifier_probability'] is None))
                require(type(m['probability_label_match']) is int and m['probability_label_match'] in (0, 1, 2))
                require(m['probability_source'] == 2 or m['probability_label_match'] == 0)
    clean = dict(base, rows=[dict(r, memberships=[{k: v for k, v in m.items() if k not in
        ('submitted_number_reason', 'writer_actions_reason', 'probability_source', 'probability_label_match')} for m in r['memberships']]) for r in base['rows']])
    core.validate_public(clean)


def execute(spec, input_root, source_root, output, cache, allow_download=False):
    require(spec['schema'] == 'P142-full-source-note-export-v1' and set(spec['banks']) == set(BANKS))
    require(all(sha((source_root / rel).read_bytes()) == h for rel, h in spec['source_files'].items()))
    core = load_core(source_root, spec)
    all_text, lengths, receipts, token_provenance, probability_provenance = {}, {}, {}, {}, {}
    predict = frozen_predictor(source_root, input_root, spec)
    manifest = dict(schema_version=2, banks=[])
    cache.mkdir(parents=True, exist_ok=True)
    # Temporary literal notes never enter the durable output directory.
    with tempfile.TemporaryDirectory(prefix='p142-private-', dir=cache) as temp:
        for bank in BANKS:
            b = spec['banks'][bank]
            cfg = load(input_root, b['profile'])['cfg']
            require(type(cfg['repo']) is str and re.fullmatch('[a-f0-9]{40}', cfg['revision']) is not None)
            require(cfg['repo'] == b['model'] and cfg['revision'] == b['revision'])
            if b['kind'] == 'large_source_bank':
                records = extract_large(load(input_root, b['source']), cfg)
            elif b['kind'] == 'audited_source_notes':
                records = extract_audit(load(input_root, b['notes']), load(input_root, b['outcomes']),
                    load(input_root, b['plan']), cfg, b['audit_count'], load(input_root, b['classification']))
            elif b['kind'] == 'dev_raw_records':
                records = extract_dev(load(input_root, b['gate']), artifact_path(input_root, b['records_ref']), cfg)
            else:
                raise ValueError('unknown native source adapter')
            require(len(records) == 1600)
            present = [r for r in records if r is not None]
            for r in present:
                core.validate_record(r)
                require(r['note_id'] not in all_text or all_text[r['note_id']] == r['text'])
                all_text[r['note_id']] = r['text']
            probability_provenance[bank] = fill_probabilities(present, predict)
            length, token_provenance[bank] = native_length(cfg, cache, allow_download)
            lengths[bank] = {r['note_id']: length(r['text']) if length else None for r in present}
            receipts[bank] = dict(source_attempts=1600, available_notes=len(present),
                absent_notes=1600-len(present), token_lengths_available=sum(v is not None for v in lengths[bank].values()),
                stored_probabilities=sum(p['source'] == 1 for p in probability_provenance[bank].values()),
                recomputed_probabilities=sum(p['source'] == 2 for p in probability_provenance[bank].values()),
                recomputed_label_mismatches=sum(p['label_match'] == 2 for p in probability_provenance[bank].values()),
                missing_probabilities=sum(r['classifier_probability'] is None for r in present),
                submitted_numbers_available=sum(r['submitted_number'] is not None for r in present),
                writer_actions_available=sum(r['writer_actions_used'] is not None for r in present))
            data = json.dumps(present, sort_keys=True, allow_nan=False).encode()
            path = Path(temp) / (bank + '.json'); path.write_bytes(data)
            upstream = [dict(artifact=v['ref'], sha256=v['sha256']) for v in b.values()
                        if type(v) is dict and 'ref' in v and 'sha256' in v]
            manifest['banks'].append(dict(bank=bank, model=cfg['repo'], checkpoint=cfg['revision'],
                source=dict(artifact='private-normalized-' + bank, sha256=sha(data), local_path=str(path), upstream_sources=upstream),
                profile=dict(writer_profile=cfg['repo'], tokenizer_id=cfg['repo'], tokenizer_revision=cfg['revision'],
                    local_cached_path=None, tokenizer_files={}, transformers_version=EXPECTED_PACKAGES['transformers'],
                    use_fast=True, add_special_tokens=False)))
        result = core.export(manifest)
        for row in result['rows']:
            row[EXACT_PATH_FIELD] = int(re.search(EXACT_PATH_REGEX, all_text[row['note_id']]) is not None)
            for m in row['memberships']:
                m['token_length'] = lengths[m['bank']][row['note_id']]
                m['token_length_reason'] = int(m['token_length'] is None)
        validate_public(core, result)
        # Closed-schema per-membership reason codes for unavailable optional fields.
        for row in result['rows']:
            for m in row['memberships']:
                m['submitted_number_reason'] = int(m['contains_submitted_number'] is None)
                m['writer_actions_reason'] = int(m['writer_actions_used'] is None)
                p = probability_provenance[m['bank']][row['note_id']]
                m['probability_source'] = p['source']
                m['probability_label_match'] = p['label_match']
    require(sum(len(r['memberships']) for r in result['rows']) == sum(r['available_notes'] for r in receipts.values()))
    output.mkdir(parents=True, exist_ok=False)
    def put(name, value):
        with (output / name).open('x') as f:
            json.dump(value, f, sort_keys=True, allow_nan=False, separators=(',', ':')); f.write('\n')
    validate_public(core, result)
    put('note_features.json', result)
    anchors = []
    for bank in BANKS:
        for b in spec['banks'][bank].values():
            if type(b) is dict and 'ref' in b:
                anchors.append(dict(binding=b, observed_sha256=sha(artifact_path(input_root, b['ref']).read_bytes())))
    anchors.append(dict(binding=spec['classifier'], observed_sha256=sha(artifact_path(input_root, spec['classifier']['ref']).read_bytes())))
    put('input_provenance.json', anchors)
    put('coverage.json', dict(schema_version=1, banks=receipts, unique_notes=len(result['rows']),
        source_attempts=9600, generation_calls=0, classifier_fit_calls=0,
        classifier_inference_notes=sum(v['recomputed_probabilities'] for v in receipts.values())))
    # Metadata only: no literals, token IDs, native record contents or free-form errors.
    put('tokenizer_provenance.json', token_provenance)
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True); parser.add_argument('--sha256', required=True)
    parser.add_argument('--input-root', required=True); parser.add_argument('--source-root', required=True)
    parser.add_argument('--output', required=True); parser.add_argument('--cache', required=True)
    parser.add_argument('--allow-tokenizer-download', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    try:
        spec = checked(args.spec, args.sha256)
        # Suppress tokenizer/library diagnostics; only fixed counts are logged.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            execute(spec, Path(args.input_root), Path(args.source_root), Path(args.output), Path(args.cache), args.allow_tokenizer_download)
        print('{"complete":true,"banks":6,"source_attempts":9600,"generation_calls":0,"classifier_fit_calls":0}')
    except Exception as exc:
        # No exception messages or record values: only source locations for repair.
        import traceback
        failure = Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR']) / 'runtime/p142_notes_failure.json'
        failure.parent.mkdir(parents=True, exist_ok=True)
        frames = traceback.extract_tb(exc.__traceback__)
        with failure.open('x') as f:
            json.dump(dict(failed=True, source_lines=[dict(file=Path(v.filename).name, line=v.lineno) for v in frames],
                           reason=1, generation_calls=0, classifier_fit_calls=0), f, sort_keys=True)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        parser.exit(2, 'P142 note export failed; inspect inputs privately\n')


if __name__ == '__main__':
    main()
