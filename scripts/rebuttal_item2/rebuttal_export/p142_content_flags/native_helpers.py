"""Unchanged source-adapter functions; see source_snapshot.json."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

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
