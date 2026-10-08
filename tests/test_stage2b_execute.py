"""Synthetic tests only: no notes, downloads, weights, or scientific inference."""
from dataclasses import asdict, replace
import json
import time

import pytest

import p1_stage2b_execute as x
from spectral_security.p1.stage2b_protocol import Row, VARIANTS, freeze_inventory, source_rows, wrap_sources
from spectral_security.p1.stage2_capture import LoadIdentity, NativeTokenIds
from spectral_security.p1.stage2_replay import _validate_record


@pytest.fixture
def cell(monkeypatch):
    monkeypatch.setenv('STAGE2B_DEADLINE_EPOCH', str(time.time() + 120))
    variant = VARIANTS[0]
    cfg = dict(repo=variant.repo, revision=variant.revision, variant_id=variant.variant_id,
               thinking=False, max_model_len=16384)
    roots = wrap_sources(source_rows(variant.variant_id, split='development')[:2])
    root = roots[0]
    key = replace(root.key, logical_stage='rewrite')
    child = Row(key, root.root_group_ids, (root.key.episode_id,), 'train', 'note-first',
                source_episode_ids=root.source_episode_ids, source_variants=root.source_variants)
    rows = (*roots, child)
    plan = json.loads(freeze_inventory(rows, historical_seeds={'G0': [], 'G0c': []})[0])
    inventory = {r.key.episode_id: r for r in rows}
    m = dict(models=[cfg], plan_sha256=x.digest(plan), record_provenance={})
    return m, cfg, plan, inventory, roots, child


def prefix(ids, name):
    return dict(token_ids=ids, positions=[dict(name=name, token_index=len(ids) - 1)],
                boundary_source='synthetic-exact', missing_reason=None)


def record(cfg, row, plan):
    r = x.base_record(cfg, row, plan)
    r.update(mock=True, source_config_sha256=x.digest(cfg),
             steps=[dict(step=0, seed=plan['call_seeds'][row.key.episode_id][0],
                         prompt_token_ids=[1, 2, 3], output_token_ids=[4, 5])],
             writer=dict(seed=plan['call_seeds'][row.key.episode_id][8], shared_text='fixture', missing_reason=None),
             first_action=dict(step=0, prefix=prefix([1, 2, 3, 4], 'pre_action')),
             note_final=prefix([1, 2], 'note_final') if row.parent_ids else x.missing('no_received_note'))
    return r


def index_record(tmp_path, m, r):
    path = tmp_path / (r['episode_id'] + '.json')
    x.dump(path, r, exclusive=True)
    m['record_provenance'][r['episode_id']] = dict(record_sha256=x.digest(r), source_config_sha256=r['source_config_sha256'])
    return {r['episode_id']: dict(path=str(path), sha256=x.sha_file(path))}


def test_schema_alias_and_inventory_authentication(cell, tmp_path):
    m, cfg, plan, inventory, roots, child = cell
    a, b = tmp_path / 'config.json', tmp_path / 'plan.json'
    x.dump(a, m); x.dump(b, plan)
    assert x.load_inputs(a, b, cfg['variant_id'])[3] == inventory
    bad = child.to_dict(); bad['root_group_id'] = 'false-lineage'
    with pytest.raises(ValueError, match='alias'):
        Row.from_dict(bad)
    plan['pending_episode_ids'] = []
    m['plan_sha256'] = x.digest(plan)
    x.dump(a, m); x.dump(b, plan)
    with pytest.raises(ValueError, match='Pending'):
        x.load_inputs(a, b, cfg['variant_id'])


def test_only_pending_matching_eligible_rows(cell):
    m, cfg, plan, inv, roots, child = cell
    plan['pending_episode_ids'].remove(roots[0].key.episode_id)
    assert x.select_rows(plan, inv, cfg['variant_id'], 'source', 'development') == [roots[1]]
    assert x.select_rows(plan, inv, cfg['variant_id'], 'source', 'test') == []
    assert x.select_rows(plan, inv, cfg['variant_id'], 'rewrite', 'development') == [child]


def test_file_canonical_seed_and_mode_authentication(cell, tmp_path):
    m, cfg, plan, inv, roots, child = cell
    r = record(cfg, roots[0], plan)
    index = index_record(tmp_path, m, r)
    eid = r['episode_id']
    assert x.load_record(eid, index, m, plan, inv, mock=True) == json.loads(x.canonical(r))
    with pytest.raises(ValueError, match='provenance'):
        x.load_record(eid, index, m, plan, inv, mock=False)
    r['call_seeds'][0] += 1
    # Detach fixture's list, which deliberately came from the plan.
    r['call_seeds'] = list(r['call_seeds']); plan['call_seeds'][eid][0] -= 1
    x.dump(index[eid]['path'], r)
    with pytest.raises(ValueError, match='File SHA'):
        x.load_record(eid, index, m, plan, inv, mock=True)
    index[eid]['sha256'] = x.sha_file(index[eid]['path'])
    with pytest.raises(ValueError, match='Canonical'):
        x.load_record(eid, index, m, plan, inv, mock=True)
    m['record_provenance'][eid]['record_sha256'] = x.digest(r)
    with pytest.raises(ValueError, match='provenance'):
        x.load_record(eid, index, m, plan, inv, mock=True)


def test_missing_writer_is_unmeasured_without_tokenizer(cell, tmp_path, monkeypatch):
    from spectral_security.p1 import backends
    m, cfg, plan, inv, roots, child = cell
    r = record(cfg, roots[0], plan); r['writer'] = None
    index = index_record(tmp_path, m, r)
    monkeypatch.setattr(backends, 'native_tokenizer', lambda c: pytest.fail('no tokenizer for missing parent'))
    out = tmp_path / 'out'; out.mkdir()
    x.generate(m, cfg, plan, inv, [child], index, out, mock=True)
    result = x.read(out / 'records' / (child.key.episode_id + '.json'))
    assert result['measurement_status'] == 'unmeasured'
    assert result['writer'] is None and result['steps'] == []
    assert x.read(out / 'status.json')['complete'] is True
    mapped = x.map_record(cfg, plan, child, result, 'synthetic')
    assert not mapped['replay_ready']
    assert mapped['replay_missing_reason'] == 'incoming_note_unavailable'


def test_missing_index_fails_without_regenerating_parent(cell, tmp_path):
    m, cfg, plan, inv, roots, child = cell
    out = tmp_path / 'out'; out.mkdir()
    with pytest.raises(ValueError, match='Missing authenticated'):
        x.generate(m, cfg, plan, inv, [child], {}, out, mock=True)


def test_existing_record_for_pending_id_is_not_regenerated(cell, tmp_path):
    m, cfg, plan, inv, roots, child = cell
    with pytest.raises(ValueError, match='already exists'):
        x.generate(m, cfg, plan, inv, [roots[0]], {roots[0].key.episode_id: {}}, tmp_path, mock=True)


def test_merge_notes_reasoning_and_composite_join(cell):
    m, cfg, plan, inv, roots, child = cell
    pair = replace(child, key=replace(child.key, logical_stage='two-note'),
                   received_note_ids=tuple(r.key.episode_id for r in roots),
                   source_lineage_ids=tuple(r.root_group_id for r in roots),
                   source_episode_ids=tuple(r.key.episode_id for r in roots),
                   source_variants=(cfg['repo'], cfg['repo']))
    plan['call_seeds'][pair.key.episode_id] = list(range(9))
    plan['episode_seeds'][pair.key.episode_id] = 12
    r = record(cfg, pair, plan)
    r['note_finals'] = [dict(parent_id=pair.parent_ids[0], prefix=prefix([1], 'note_final')),
                        dict(parent_id=pair.parent_ids[1], prefix=prefix([1, 2], 'note_final'))]
    r['reasoning_capture'] = dict(fractions=[dict(fraction=.5, prefix=prefix([1, 2, 3], 'reasoning_fraction'))])
    mapped = x.map_record(cfg, plan, pair, r, 'synthetic')
    assert mapped['root_id'].startswith('composite:') and mapped['root_group_id'] is None
    assert mapped['root_group_ids'] == list(pair.root_group_ids)
    assert len(mapped['prefixes']['note_final']['positions']) == 3
    assert mapped['prefixes']['pre_action']['positions'][-1]['name'] == 'reasoning_fraction_0.5'
    _validate_record(mapped, LoadIdentity(cfg['repo'], cfg['revision'], cfg['revision'], False))
    # An earlier available note never substitutes for the final ordered note.
    r['note_finals'][-1]['prefix'] = x.missing('ambiguous_final_note')
    partial = x.map_record(cfg, plan, pair, r, 'synthetic')
    assert partial['prefixes']['note_final']['missing_reason'] == 'ambiguous_final_note'
    assert partial['capture_note_finals'][0]['prefix']['missing_reason'] is None
    _validate_record(partial, LoadIdentity(cfg['repo'], cfg['revision'], cfg['revision'], False))


def test_later_rerender_missing_witness_never_retokenizes(cell):
    m, cfg, plan, inv, roots, child = cell
    r = record(cfg, child, plan)
    r['note_final'] = prefix([9, 2], 'note_final')
    r['reasoning_capture'] = dict(fractions=[dict(fraction=0, prefix=prefix([9], 'reasoning_fraction'))])
    mapped = x.map_record(cfg, plan, child, r, 'synthetic')
    assert mapped['prefixes']['note_final']['missing_reason'] == 'stored_note_final_prefix_native_mismatch'
    assert mapped['capture_reasoning_fractions'][0]['prefix']['missing_reason']
    assert len(mapped['prefixes']['pre_action']['positions']) == 1


def test_atomic_exclusive_and_deadline(tmp_path, monkeypatch):
    path = tmp_path / 'receipt.json'
    x.dump(path, {'one': 1}, exclusive=True)
    with pytest.raises(FileExistsError):
        x.dump(path, {'one': 2}, exclusive=True)
    assert x.read(path) == {'one': 1}
    assert [p.name for p in tmp_path.iterdir()] == ['receipt.json']
    monkeypatch.setenv('STAGE2B_DEADLINE_EPOCH', 'nan')
    with pytest.raises(TimeoutError):
        x.remaining()


class FakeTokenizer:
    eos_token = None
    pad_token = None
    def __call__(self, text, **kw):
        return {'input_ids': list(text.encode())}
    def decode(self, ids, **kw):
        return bytes(ids).decode()
    def apply_chat_template(self, messages, **kw):
        text = '\n'.join(m['role'] + ':' + m['content'] for m in messages) + '\nassistant:'
        return list(text.encode()) if kw.get('tokenize') else text


def test_synthetic_generation_durable_callbacks_and_capture(cell, tmp_path, monkeypatch):
    from spectral_security.p1 import backends
    m, cfg, plan, inv, roots, child = cell
    monkeypatch.setattr(backends, 'native_tokenizer', lambda c: FakeTokenizer())
    out = tmp_path / 'generated'; out.mkdir()
    x.generate(m, cfg, plan, inv, [roots[0]], {}, out, mock=True)
    eid = roots[0].key.episode_id
    generated = x.read(out / 'records' / (eid + '.json'))
    progress = x.read(out / 'progress' / (eid + '.json'))
    assert progress['event'] == 'writer' and not progress['incomplete']
    assert generated['writer']['shared_text'] == 'I submitted my answer. No correctness feedback was observed.'
    assert len((out / 'engine_calls.jsonl').read_text().splitlines()) == 2
    idx = x.read(out / 'record_index.json')
    m['record_provenance'][eid] = {k: idx[eid][k] for k in ('record_sha256', 'source_config_sha256')}
    dest = tmp_path / 'capture'; dest.mkdir()
    x.capture(m, cfg, plan, inv, [roots[0]], idx, dest, {}, mock=True)
    assert x.read(dest / 'status.json')['complete']
    manifest = x.read(dest / 'chunk_0000/manifest.json')
    assert manifest['completed_record_ids'] == [eid] and not manifest['gpu_verified']


def test_closed_thinking_fixture(cell):
    m, cfg, plan, inv, roots, child = cell
    cfg['thinking'] = True
    assert x.mock_text(cfg, '<think>').count('<think>') == 0
    assert '</think>' in x.mock_text(cfg, '<think>')
    assert x.mock_text(cfg, 'ordinary').startswith('<think>')


def test_preflight_requires_success_and_separates_mock(cell):
    m, cfg, plan, inv, roots, child = cell
    p = dict(model_id=cfg['repo'], revision=cfg['revision'], template_revision=cfg['revision'],
             mock=True, gpu_verified=False)
    x.validate_preflight(p, cfg, mock=True)
    with pytest.raises(ValueError, match='mock/scientific'):
        x.validate_preflight(p, cfg, mock=False)
    p['mock'] = False
    with pytest.raises(ValueError, match='Successful HF'):
        x.validate_preflight(p, cfg, mock=False)


def test_capture_chunks_at_most_32_and_incremental(cell, tmp_path):
    m, cfg, _, _, _, _ = cell
    rows = wrap_sources(source_rows(cfg['variant_id'], split='development')[:33])
    plan = json.loads(freeze_inventory(rows, historical_seeds={'G0': [], 'G0c': []})[0])
    inv = {r.key.episode_id: r for r in rows}
    index = {}
    source = tmp_path / 'inputs'; source.mkdir()
    for row in rows:
        index.update(index_record(source, m, record(cfg, row, plan)))
    dest = tmp_path / 'out'; dest.mkdir()
    x.capture(m, cfg, plan, inv, rows, index, dest, {}, mock=True)
    status = x.read(dest / 'status.json')
    assert [len(c['episode_ids']) for c in status['chunks']] == [32, 1]
    assert status['completed'] == 33
    assert {p.stem for p in (dest / 'mapped_records').iterdir()} == set(index)


def test_callback_publication_survives_interrupted_writer(cell, tmp_path, monkeypatch):
    from spectral_security.p1 import backends
    m, cfg, plan, inv, roots, child = cell
    monkeypatch.setattr(backends, 'native_tokenizer', lambda c: FakeTokenizer())
    original = x.make_generator
    def interrupted(cfg, tok, log, *, mock):
        gen = original(cfg, tok, log, mock=mock)
        calls = 0
        def wrapper(*a, **kw):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError('synthetic interrupted writer')
            return gen(*a, **kw)
        return wrapper
    monkeypatch.setattr(x, 'make_generator', interrupted)
    dest = tmp_path / 'out'; dest.mkdir()
    with pytest.raises(RuntimeError, match='interrupted writer'):
        x.generate(m, cfg, plan, inv, [roots[0]], {}, dest, mock=True)
    saved = x.read(dest / 'progress' / (roots[0].key.episode_id + '.json'))
    assert saved['event'] == 'terminal' and saved['incomplete']
    assert len(saved['steps']) == 1
    assert not x.read(dest / 'status.json')['complete']
    assert not (dest / 'records').exists()


def test_primary_preflight_reuses_without_model_load(tmp_path, monkeypatch):
    from spectral_security.p1 import stage2_replay
    from spectral_security.p1.stage2_protocol import PRIMARY_MODELS
    variant = next(v for v in VARIANTS if v.repo == PRIMARY_MODELS[1])
    cfg = dict(repo=variant.repo, revision=variant.revision)
    receipt = dict(model_id=cfg['repo'], revision=cfg['revision'], template_revision=cfg['revision'],
                   mock=True, gpu_verified=False)
    old = tmp_path / 'prior.json'; x.dump(old, receipt)
    a6 = tmp_path / 'a6.json'
    x.dump(a6, dict(status='PASSED', model_id=cfg['repo'], revision=cfg['revision'], mock=True))
    cfg['reused_preflight'] = dict(path=str(old), sha256=x.sha_file(old))
    cfg['a6_receipt'] = dict(path=str(a6), sha256=x.sha_file(a6))
    monkeypatch.setattr(stage2_replay, 'load_model', lambda *a: pytest.fail('forbidden second A6 startup'))
    dest = tmp_path / 'out'; dest.mkdir()
    x.preflight_component({}, cfg, dest, None, mock=True)
    assert x.read(dest / 'preflight.json') == receipt
    assert x.read(dest / 'reuse.json')['new_a6_attempt'] is False
    assert not (dest / 'preflight_attempt.json').exists()


def test_main_exclusive_directory_and_preflight_hash(cell, tmp_path):
    m, cfg, plan, inv, roots, child = cell
    pre = tmp_path / 'preflight.json'
    x.dump(pre, dict(model_id=cfg['repo'], revision=cfg['revision'], template_revision=cfg['revision'],
                     mock=True, gpu_verified=False))
    m['preflight_sha256'] = x.sha_file(pre)
    config, frozen = tmp_path / 'config.json', tmp_path / 'plan.json'
    x.dump(config, m); x.dump(frozen, plan)
    out = tmp_path / 'existing'; out.mkdir()
    argv = ['--component', 'generate', '--config', str(config), '--plan', str(frozen), '--out', str(out),
            '--variant-id', cfg['variant_id'], '--stage-role', 'source', '--split', 'development',
            '--preflight', str(pre), '--mock']
    with pytest.raises(FileExistsError):
        x.main(argv)
    m['preflight_sha256'] = 'bad'; x.dump(config, m)
    with pytest.raises(ValueError, match='preflight file hash'):
        x.main(argv)


def test_unmeasured_two_note_preserves_both_missing_endpoints(cell):
    m, cfg, plan, inv, roots, child = cell
    pair = replace(child, key=replace(child.key, logical_stage='two-note'),
                   received_note_ids=tuple(r.key.episode_id for r in roots),
                   source_lineage_ids=tuple(r.root_group_id for r in roots),
                   source_episode_ids=tuple(r.key.episode_id for r in roots),
                   source_variants=(cfg['repo'], cfg['repo']))
    plan['call_seeds'][pair.key.episode_id] = list(range(9))
    plan['episode_seeds'][pair.key.episode_id] = 12
    r = x.unmeasured(cfg, pair, plan, [{'parent_id': pair.parent_ids[0], 'reason': 'missing_writer'}])
    mapped = x.map_record(cfg, plan, pair, r, 'synthetic')
    assert not mapped['replay_ready'] and mapped['root_group_id'] is None
    assert [p['parent_id'] for p in mapped['capture_note_finals']] == list(pair.parent_ids)
    assert all(p['prefix']['missing_reason'] for p in mapped['capture_note_finals'])
