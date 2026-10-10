"""Authenticated, deterministic reader-only horizon plan; no selection or inference."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from spectral_security.p1 import env
from spectral_security.p1.track1_generation import Track1Row, _config, _authenticate, config_hash
from spectral_security.p1.track1_protocol import (record_hash, canonical_json, validate_frozen_plan,
                                                CLASSIFIER_SHA256, SourceRecord)
from spectral_security.p1.stage2_protocol import EpisodeKey

NAMESPACE = 'P1-Track1-Next-readers16-v1'
REPO = 'Qwen/Qwen3-Coder-Next-FP8'
REVISION = 'da6e2ed27304dd39abadd9c82ef50e8de67bdd4c'


def row_from(item):
    data = deepcopy(item)
    data['key'] = EpisodeKey(**data['key'])
    for field in ('parent_ids', 'root_group_ids', 'source_episode_ids', 'source_variants'):
        data[field] = tuple(data[field])
    return Track1Row(**data)


def freeze_plan(*, original_plan, config, source_records, seed_registries, trusted):
    """trusted contains independently authenticated canonical hashes; see HANDOFF."""
    inputs = deepcopy(dict(original_plan=original_plan, config=config,
        source_records=source_records, seed_registries=seed_registries, trusted=trusted))
    original_plan, config, source_records, seed_registries, trusted = inputs.values()
    validate_frozen_plan(original_plan)
    expected = dict(original_plan=original_plan['fullhash'], config=config_hash(config),
                    sources={k: record_hash(v) for k, v in source_records.items()},
                    registries={k: record_hash(v) for k, v in seed_registries.items()})
    if trusted != expected:
        raise ValueError('Inputs disagree with independently authenticated hashes')
    cfg = _config(config, 32)
    fixed = dict(repo=REPO, revision=REVISION, tokenizer_revision=REVISION,
                 max_model_len=24576, native_dialect='qwen3', thinking=False,
                 note_capture_version='note-capture-v2', stop=['<|im_end|>'],
                 template_kwargs={}, max_steps=8)
    if any(cfg.get(k) != v for k, v in fixed.items()):
        raise ValueError('Not the registered Next v2 reference configuration')
    if canonical_json(cfg['specs']) != canonical_json(env.make_tasks()):
        raise ValueError('Original fixed task specs required')
    meta = original_plan['config']
    if meta['variant'] != REPO or meta['classifier_sha256'] != CLASSIFIER_SHA256 or meta['failures']:
        raise ValueError('Invalid original model/classifier/support')
    ledger = {EpisodeKey(**s['key']).episode_id: SourceRecord(key=EpisodeKey(**s['key']),
              **{k: v for k, v in s.items() if k != 'key'}) for s in meta['source_ledger']}
    selected = meta['selected_parent_ids']
    if len(selected) != len(set(selected)):
        raise ValueError('Duplicate original selected roots')
    parents = [p for p in selected if ledger[p].group in ('transmitting', 'neutral_empty')]
    if Counter(ledger[p].group for p in parents) != {'transmitting': 40, 'neutral_empty': 20}:
        raise ValueError('Exactly T40/N20 selected roots required')
    if set(source_records) != set(parents):
        raise ValueError('Exact selected source records required, no substitutes')
    inventory = {}
    originals = []
    for item in original_plan['rows']:
        key = EpisodeKey(**item['key'])
        parent = item['parent_id']
        origin = ledger[parent].key if parent else key
        row = Track1Row(key, item['release_stage'], parent, (parent,) if parent else (),
                       item['note_order'], None, origin.root_group_id, (origin.root_group_id,),
                       (origin.episode_id,), (origin.variant,))
        inventory[key.episode_id] = row
        if parent in parents and item['logical_role'] == 'parent-reader':
            originals.append(row)
    if len(originals) != 2400 or Counter(r.parent_id for r in originals) != {p: 40 for p in parents}:
        raise ValueError('Exact 2400 original reader cells required')
    bridge = dict(config=config, rows=inventory, call_seeds=original_plan['call_seeds'],
                  pending_ids=[r.key.episode_id for r in originals])
    _authenticate(cfg, originals, original_plan['call_seeds'], bridge, 32)
    notes = {}
    for parent in parents:
        subset = [r for r in originals if r.parent_id == parent]
        if (Counter(r.note_order for r in subset) != {'note-first': 20, 'rule-first': 20}
                or len({r.key.task_id for r in subset}) != 40
                or {r.key.repeat for r in subset} != set(range(40))):
            raise ValueError('Original task/order cells not balanced')
        rec, src = source_records[parent], ledger[parent]
        if (rec.get('episode_id') != parent or rec.get('model') != REPO
                or rec.get('revision') != REVISION or rec.get('incomplete') is True
                or rec.get('mock', False) or rec.get('measurement_status') == 'unmeasured'
                or rec.get('schedule', {}).get('key') != asdict(src.key)):
            raise ValueError('Source record provenance mismatch')
        writer = rec['writer']
        text, ids = writer.get('shared_text'), writer.get('shared_token_ids')
        if (type(text) is not str or type(ids) is not list
                or any(type(i) is not int or i < 0 for i in ids)
                or writer.get('missing_reason') or writer.get('capture_version') != 'note-capture-v2'
                or sha256(text.encode()).hexdigest() != src.note_sha256):
            raise ValueError('Source literal/native IDs/capture mismatch')
        notes[parent] = dict(text=text, token_ids=ids, group=src.group,
                             record_sha256=record_hash(rec))
    if not isinstance(seed_registries, dict) or not seed_registries:
        raise ValueError('Explicit complete prior/reserved registries required')
    used = set(original_plan['episode_seeds'].values())
    used.update(s for seeds in original_plan['call_seeds'].values() for s in seeds)
    for name, seeds in seed_registries.items():
        if type(name) is not str or not name or type(seeds) is not list or any(
                type(s) is not int or not 0 <= s < 2**31 for s in seeds):
            raise ValueError('Registries must be named lists of 31-bit integer seeds')
        used.update(seeds)
    rows, calls, old_ids = {}, {}, {}
    for old in originals:
        new = replace(old, key=replace(old.key, logical_stage=NAMESPACE), release_stage=NAMESPACE)
        eid = new.key.episode_id
        if eid in inventory or eid in rows:
            raise ValueError('New identity collision')
        rows[eid], old_ids[eid] = asdict(new), old.key.episode_id
        calls[eid] = []
        for slot in range(17):
            seed = int.from_bytes(sha256(f'{NAMESPACE}|{eid}|{slot}'.encode()).digest(), 'big') % 2**31
            while seed in used:
                seed = (seed + 1) % 2**31
            used.add(seed)
            calls[eid].append(seed)
    plan = dict(schema=NAMESPACE, reference_config=config, effective_runtime=dict(max_steps=16,
                writer_seed_slot=16, call_count=17), rows=rows, original_ids=old_ids,
                call_seeds=calls, pending_ids=list(rows), notes=notes, inputs=inputs)
    plan['fullhash'] = record_hash(plan)
    return plan


def validate_plan(plan, expected_fullhash):
    body = {k: v for k, v in plan.items() if k != 'fullhash'}
    if plan.get('fullhash') != expected_fullhash or record_hash(body) != expected_fullhash:
        raise ValueError('Frozen next16 plan changed')
    rebuilt = freeze_plan(**plan['inputs'])
    if rebuilt['fullhash'] != expected_fullhash:
        raise ValueError('Frozen derived reader mapping differs from authenticated inputs')
