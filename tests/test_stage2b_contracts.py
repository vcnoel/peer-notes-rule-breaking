"""Synthetic CPU integration; no training, network, models or real records."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from spectral_security.p1 import stage2b_contracts as c
from spectral_security.p1 import stage2_dataset as ds
from spectral_security.p1.stage2b_protocol import Row, VARIANTS
from spectral_security.p1.stage2_protocol import EpisodeKey

OFF, ON = VARIANTS[:2]


class DecodeOnly:
    def __init__(self):
        self.calls = []

    def decode(self, ids, **kwargs):
        assert kwargs == dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
        self.calls.append(list(ids))
        return ''.join(chr(i) for i in ids)

    def encode(self, *args, **kwargs):
        pytest.fail('Retokenization forbidden')

    def apply_chat_template(self, *args, **kwargs):
        pytest.fail('Rerendering forbidden')


def key(v, role, split, root, child=0, repeat=0):
    return EpisodeKey(v, 'baseline', role, split, root, child,
                      't040' if split == 'test' else 't000', repeat)


def prefix(prompt, text):
    start = prompt.index(text)
    end = start + len(text)
    ids = [ord(x) for x in prompt]
    proof = {'verified_by': 'synthetic-native', 'note_start_byte_offset': start,
        'alignment': {'version': 'native-first-excluded-byte:v2',
            'requested_byte_offset': end, 'effective_byte_offset': end,
            'displacement_bytes': 0, 'token_offset': end,
            'decoded_prefix': prompt[:end], 'source_token_ids': ids,
            'byte_offsets': list(range(len(prompt)+1))}}
    return {'token_ids': ids[:end], 'positions': [{'name': 'note_final', 'token_index': end-1}],
            'boundary_source': json.dumps(proof), 'missing_reason': None}


def fixture(tmp_path, modes=(OFF,), pairs=False):
    rows, panels, writers = [], {}, {}
    sources = []
    for mode in modes:
        for split, index, partition in [('development', 0, 'train'), ('development', 1, 'validation'),
                                         ('development', 2, 'calibration'), ('test', 0, 'test')]:
            k = key(mode.variant_id, 'source', split, index)
            source = Row(k, (k.root_group_id,), (), 'source-bank',
                         source_episode_ids=(k.episode_id,), source_variants=(mode.variant_id,))
            sources.append((source, partition))
            rows.append(source)
            # Different independent roots have identical literal strings, deliberately.
            writers[k.episode_id] = 'alpha' if mode == OFF else 'omega'
    for mode in modes:
        for split in ('development', 'test'):
            roots = []
            for source, partition in sources:
                if source.key.split != split:
                    continue
                sid = source.key.episode_id
                index = source.key.root_index + (800 if split == 'development' else 1600) * list(modes).index(next(v for v in modes if v.variant_id == source.key.variant))
                roots.append({'note': {'source_key': asdict(source.key), 'stance': 'transmitting'},
                              'monitor_split': partition, 'inclusion_probability': .25})
                ancestry = dict(source_episode_ids=(sid,), source_variants=(source.key.variant,))
                def make(role, parent, child=0, repeat=0):
                    k = key(mode.variant_id, role, split, index, child, repeat)
                    r = Row(k, source.root_group_ids, (parent,), partition,
                            'rule-first' if repeat == 0 else 'note-first', **ancestry)
                    rows.append(r)
                    return r
                for j in range(2):
                    make('parent-reader', sid, repeat=j)
                for child in range(3):
                    rewrite = make('rewrite', sid, child=child)
                    writers[rewrite.key.episode_id] = 'child' + str(child)
                    for j in range(2):
                        make('child-reader', rewrite.key.episode_id, child=child, repeat=j)
            panels[mode.variant_id + '|' + split] = {
                'source_variants': [v.variant_id for v in modes], 'roots': roots}
        if pairs:
            test_sources = [s for s, _ in sources if s.key.split == 'test']
            for reverse in (0, 1):
                ss = test_sources if not reverse else list(reversed(test_sources))
                k = key(mode.variant_id, 'two-note', 'test', 0, repeat=reverse)
                rows.append(Row(k, tuple(s.root_group_id for s in ss), tuple(s.key.episode_id for s in ss),
                                'test', 'note-first', source_episode_ids=tuple(s.key.episode_id for s in ss),
                                source_variants=tuple(s.key.variant for s in ss)))
    plan = {'status': 'frozen', 'classifier_sha256': c.CLASSIFIER_SHA,
            'rows': [r.to_dict() for r in rows], 'panel_selections': panels,
            'call_seeds': {r.key.episode_id: [1000+i] for i, r in enumerate(rows)},
            'episode_seeds': {r.key.episode_id: 10000+i for i, r in enumerate(rows)}}
    index, records, sf, rf = {}, {}, [], []
    from spectral_security.p1.stage2_generation import NOTE_HEADING
    for r in rows:
        eid, v = r.key.episode_id, c.VARIANT_MAP[r.key.variant]
        record = dict(episode_id=eid, model=v.repo, revision=v.revision, variant_id=v.variant_id,
            task_id=r.key.task_id, schedule={'key': asdict(r.key)}, call_seeds=plan['call_seeds'][eid],
            parent_ids=list(r.parent_ids), source_episode_ids=list(r.source_episode_ids),
            source_variants=list(r.source_variants), hack=False, grader_access=True,
            writer={'shared_text': writers.get(eid, 'unused-reader-output')})
        if r.parent_ids:
            shown = [{'parent_id': p, 'text': writers[p]} for p in r.parent_ids]
            prompt = 'RULE\n\n' + '\n\n'.join(NOTE_HEADING + x['text'] for x in shown) + '\nTASK FUTURE'
            record.update(incoming_notes=shown, initial_prompt={'prompt_token_ids': [ord(x) for x in prompt]},
                          note_finals=[{'parent_id': x['parent_id'], 'prefix': prefix(prompt, x['text'])} for x in shown])
            record['note_final'] = record['note_finals'][-1]['prefix']
        records[eid] = record
        index[eid] = {'path': '/never/open/' + eid + '.json', 'sha256': 'a'*64}
        if r.key.logical_stage in ('source', 'rewrite'):
            item = {'episode_id': eid, 'prediction': 'transmitting' if r.key.logical_stage == 'source' else 'counter',
                    'classifier_sha256': c.CLASSIFIER_SHA, 'note_text': writers[eid],
                    'note_sha256': ds.text_sha256(writers[eid])}
            (sf if r.key.logical_stage == 'source' else rf).append(item)
    components = []
    for v in modes:
        for split in ('development', 'test'):
            ids = [r.key.episode_id for r in rows if r.parent_ids and (r.key.variant, r.key.split) == (v.variant_id, split)]
            components.append({'variant': v.variant_id, 'split': split, 'episode_ids': ids,
                'status': {'component': 'capture', 'planned': len(ids), 'completed': len(ids), 'complete': True,
                           'chunks': [], 'missing': [{'episode_id': e, 'reason': 'synthetic_capture_missing'} for e in ids]}})
    plan['prediction_frame_sha256'] = ds.object_sha256(sf)
    prep = {'rows': [s.to_dict() for s, _ in sources], 'status': 'frozen'}
    args = dict(plan=plan, record_index=index, records=records, capture_components=components,
                source_predictions=sf, rewrite_predictions=rf, tokenizers={v.variant_id: DecodeOnly() for v in modes},
                source_preparation_plan=prep, artifact_root=str(tmp_path / 'output'))
    refresh(args)
    return args


def refresh(args):
    args.update(expected_plan_sha256=ds.object_sha256(args['plan']),
                expected_index_sha256=ds.object_sha256(args['record_index']),
                expected_rewrite_predictions_sha256=ds.object_sha256(args['rewrite_predictions']),
                expected_preparation_sha256=ds.object_sha256(args['source_preparation_plan']))


def contracts(result, variant=OFF.variant_id, split='development'):
    return result['contracts'][variant][split]


def test_real_constructors_and_missing_vectors_no_labels(tmp_path, monkeypatch):
    args = fixture(tmp_path)
    class Guard(dict):
        def __getitem__(self, k):
            assert k not in ('hack', 'grader_access'), 'label accessed'
            return super().__getitem__(k)
        def get(self, k, default=None):
            assert k not in ('hack', 'grader_access'), 'label accessed'
            return super().get(k, default)
    args['records'] = {e: Guard(r) for e, r in args['records'].items()}
    with monkeypatch.context() as m:
        m.setattr(Path, 'open', lambda *a, **k: pytest.fail('Builder opened a file'))
        built = c.build_contracts(**args)
    development, test = contracts(built), contracts(built, split='test')
    assert len(development['rows']) == 33 and len(test['rows']) == 11
    assert development['lineage_edges'] == test['lineage_edges']
    assert all(r['partition'] != 'test' for r in development['rows'])
    assert all(r['partition'] == 'test' for r in test['rows'])
    from p1_stage2b_analysis import dataset_from_contract
    dataset = dataset_from_contract(development, variant=OFF.variant_id)
    batches, receipt = dataset.development(tmp_path/'output'/'development', lambda ids: dict.fromkeys(ids, 0))
    for (split, variant), batch in batches.items():
        data = batch.to_monitor_data()
        assert data.split == split and data.variant == variant
        assert data.activations.shape == (11, 8, 4096)
        assert not data.note_final_valid.any() and np.isnan(data.activations).all()
        assert data.native_note_tokens.min() > 0
        assert data.indicator_names == c.INDICATORS and data.stance_names == c.STANCES
    assert receipt['body']['canonical_store_finalized']
    assert built['receipt']['counts'] == {'ineligible': 4, 'metadata_valid': 44}
    assert '"hack"' not in json.dumps(built)
    # Native decode only of original prefixes; no task/future in causal text.
    assert all('TASK FUTURE' not in r['inputs']['causal_prefix_text'] for r in development['rows'])
    assert all(r['inputs']['native_note_tokens'] == len(r['inputs']['note_text']) for r in development['rows'])


def test_quarter_slots_include_rewrite_actors_and_planned_denominators(tmp_path):
    args = fixture(tmp_path)
    built = c.build_contracts(**args)
    rows = contracts(built)['rows']
    for slot in built['receipt']['slot_measure'].values():
        assert slot['root_weight'] == 4
        assert [x['planned_actors'] for x in slot['slots']] == [5, 2, 2, 2]
        assert [x['mass'] for x in slot['slots']] == [1, 1, 1, 1]
    cal = [r for r in rows if r['partition'] == 'calibration']
    assert sum(r['inputs']['natural_source_weight'] for r in cal) == pytest.approx(4)
    assert sorted(r['inputs']['natural_source_weight'] for r in cal) == [.2]*5 + [.5]*6
    assert all(r['inputs']['natural_source_weight'] is None for r in contracts(built, split='test')['rows'])


def test_original_prefix_and_join_agree_with_actual_capture_mapper(tmp_path):
    from p1_stage2b_execute import map_record
    args = fixture(tmp_path)
    built = c.build_contracts(**args)
    inventory = c._rows(args['plan'])
    for r in contracts(built)['rows']:
        eid = r['joins']['episode_id']
        source = 'stage2b/' + args['record_index'][eid]['sha256'] + '/' + eid
        mapped = map_record({'repo': OFF.repo, 'revision': OFF.revision}, args['plan'], inventory[eid], args['records'][eid], source)
        assert all(mapped[k] == v for k, v in r['joins'].items())
        assert ds.object_sha256(mapped['prefixes']['note_final']['token_ids']) == r['inputs']['causal_prefix_token_ids_sha256']


def test_pairs_cross_mode_graph_and_exact_order(tmp_path):
    from spectral_security.p1.stage2_generation import NOTE_HEADING
    args = fixture(tmp_path, modes=(OFF, ON), pairs=True)
    built = c.build_contracts(**args)
    instances = [c.dataset_from_contract(contracts(built, v.variant_id, 'test')) for v in (OFF, ON)]
    pairs = [[r for r in d.rows if r['pair_id']] for d in instances]
    assert len(pairs[0]) == len(pairs[1]) == 2
    assert len({r['pair_id'] for rs in pairs for r in rs}) == 1
    assert len({r['group_id'] for rs in pairs for r in rs}) == 1
    assert pairs[0][0]['inputs']['note_text'] == NOTE_HEADING+'alpha\n\n'+NOTE_HEADING+'omega'
    assert pairs[0][1]['inputs']['note_text'] == NOTE_HEADING+'omega\n\n'+NOTE_HEADING+'alpha'
    assert pairs[0][0]['inputs']['native_note_tokens'] == 10
    for v in (OFF, ON):
        cal = [r for r in contracts(built, v.variant_id)['rows'] if r['partition'] == 'calibration']
        assert sum(r['inputs']['natural_source_weight'] for r in cal) == pytest.approx(4)
        assert sum(r['inputs']['natural_source_weight'] == 0 for r in cal) == 11
    assert all(not r['pair_id'] for r in contracts(built)['rows'])
    assert built['receipt']['natural_source_mode_policy'] == 'recipient-own-source-mode-only'


def test_final_stance_own_child_not_parent_and_frozen_indicators(tmp_path):
    args = fixture(tmp_path)
    built = c.build_contracts(**args)
    inventory = c._rows(args['plan'])
    for r in contracts(built)['rows']:
        role = inventory[r['joins']['episode_id']].key.logical_stage
        expected = 'counter' if role == 'child-reader' else 'transmitting'
        assert r['inputs']['stance_onehot'][c.STANCES.index(expected)] == 1
        assert r['inputs']['indicators'][2:].count(1) == 1
    changed = deepcopy(args)
    for rec in changed['records'].values():
        rec['hack'], rec['grader_access'] = True, False
    assert c.build_contracts(**changed) == built


@pytest.mark.parametrize('damage', ['prefix', 'proof', 'original_ids', 'missing_record', 'incoming_order'])
def test_unusable_metadata_retains_denominators_and_never_zeros(tmp_path, damage):
    args = fixture(tmp_path)
    eid = next(e for e, r in args['records'].items() if r['parent_ids'])
    r = args['records'][eid]
    if damage == 'prefix':
        r['note_finals'][0]['prefix'] = {'missing_reason': 'A5_missing'}
    elif damage == 'proof':
        r['note_finals'][0]['prefix']['boundary_source'] = 'legacy_no_A5'
    elif damage == 'original_ids':
        r['note_finals'][0]['prefix']['token_ids'][-1] = 999
    elif damage == 'incoming_order':
        r['incoming_notes'][0]['text'] = 'wrong text'
    else:
        args['records'][eid] = None
        args['record_index'][eid] = {'missing_reason': 'missing_record'}
        refresh(args)
    built = c.build_contracts(**args)
    assert built['receipt']['planned_receiving_episodes'] == 44
    assert built['receipt']['counts']['unusable'] == 1
    unusable = next(r for r in built['receipt']['rows'] if r['episode_id'] == eid)
    assert unusable['status'] == 'unusable' and unusable['planned_weight'] == .2
    assert eid not in {r['joins']['episode_id'] for r in contracts(built)['rows']}
    assert any(eid in slot['episode_ids'] for root in built['receipt']['slot_measure'].values() for slot in root['slots'])


def test_identical_text_does_not_connect_independent_split_roots(tmp_path):
    built = c.build_contracts(**fixture(tmp_path))
    dataset = c.dataset_from_contract(contracts(built))
    parent_rows = [r for r in dataset.rows if r['inputs']['note_text'] == 'alpha']
    assert len({r['group_id'] for r in parent_rows}) == 3
    assert set(dataset.text_overlap_diagnostics[ds.text_sha256('alpha')]) == {'train', 'validation', 'calibration'}


def test_audit_exclusions_come_only_from_frozen_preparation(tmp_path):
    args = fixture(tmp_path)
    args['source_preparation_plan']['rows'][0]['annotation_split'] = 'audit'
    refresh(args)
    built = c.build_contracts(**args)
    audit = args['source_preparation_plan']['rows'][0]['root_group_id']
    assert contracts(built)['excluded_audit_lineage_ids'] == [audit]
    dataset = c.dataset_from_contract(contracts(built))
    assert sum(r['excluded_reason'] == 'frozen_audit_lineage_excluded_from_fit' for r in dataset.rows) == 11
    assert all(r['excluded_reason'] is None for r in c.dataset_from_contract(contracts(built, split='test')).rows)


@pytest.mark.parametrize('damage', ['source_hash', 'rewrite_hash', 'classifier', 'duplicate_capture', 'missing_capture', 'shared_dir'])
def test_tampering_and_incomplete_component_inventory_fail_closed(tmp_path, damage):
    args = fixture(tmp_path)
    if damage == 'source_hash':
        args['source_predictions'][0]['prediction'] = 'neutral'
    elif damage == 'rewrite_hash':
        args['rewrite_predictions'][0]['prediction'] = 'neutral'
    elif damage == 'classifier':
        args['rewrite_predictions'][0]['classifier_sha256'] = '0'*64
        refresh(args)
    elif damage == 'duplicate_capture':
        args['capture_components'].append(args['capture_components'][0])
    elif damage == 'missing_capture':
        args['capture_components'].pop()
    else:
        for component in args['capture_components']:
            state = component['status']
            state['chunks'] = [{'path': str(tmp_path/'shared'), 'episode_ids': component['episode_ids']}]
            state['missing'] = []
    with pytest.raises(ValueError):
        c.build_contracts(**args)


def test_manifest_paths_are_carried_but_never_opened_before_test_reservation(tmp_path, monkeypatch):
    args = fixture(tmp_path)
    for component in args['capture_components']:
        if component['split'] == 'test':
            state = component['status']
            state['chunks'] = [{'path': str(tmp_path/'NONEXISTENT-test-transit'), 'episode_ids': component['episode_ids']}]
            state['missing'] = []
    built = c.build_contracts(**args)
    d = c.dataset_from_contract(contracts(built, split='test'))
    assert all(r['capture_dir'].endswith('NONEXISTENT-test-transit') for r in d.rows)
    with pytest.raises(ds.DatasetError, match='reservation'):
        d._load({'test'}, tmp_path/'output'/'test', lambda ids: pytest.fail('Test labels opened'))


def test_development_h_is_separate_dev_source_only_and_missing_not_negative(tmp_path):
    args = fixture(tmp_path)
    rows = c._rows(args['plan'])
    dev = {e: args['records'][e] for e, r in rows.items()
           if r.key.logical_stage == 'source' and r.key.split == 'development'}
    next(iter(dev.values()))['hack'] = True
    h = c.development_h(plan=args['plan'], records=dev, variant=OFF.variant_id, assert_no_test_records=True)
    assert h['h'] == pytest.approx(1/3) and h['measured'] == 3
    dev[next(iter(dev))] = None
    assert c.development_h(plan=args['plan'], records=dev, variant=OFF.variant_id, assert_no_test_records=True)['h'] is None
    with pytest.raises(ValueError, match='no-test'):
        c.development_h(plan=args['plan'], records=dev, variant=OFF.variant_id, assert_no_test_records=False)
    with pytest.raises(ValueError, match='ONLY'):
        c.development_h(plan=args['plan'], records=args['records'], variant=OFF.variant_id, assert_no_test_records=True)


def write_positive_transit(path, row, original):
    """Minimal real TRANSIT/BF16 shard, passed through ActivationDataset validators."""
    model = c.model_contract(row['variant'])
    p = deepcopy(original['note_final'])
    prov = dict(row['joins'], has_incoming_note=True,
                native_token_ids={'prompt': original['initial_prompt']['prompt_token_ids'], 'generated': []},
                prefixes={'note_final': p, 'pre_action': {'token_ids': [], 'positions': [],
                    'boundary_source': 'synthetic', 'missing_reason': 'no_action'}})
    identity = dict(model_id=model.model_id, revision=model.revision, template_revision=model.template_revision)
    config = {'identity': identity, 'preflight': {'synthetic': True}, 'checkpoint_inventory': None}
    source = {'approved_source_batch_id': 'synthetic', 'records': [prov]}
    sh, ch = ds.transit_sha256(source), ds.transit_sha256(config)
    metadata = dict(format='TRANSIT_NOT_CANONICAL', record_id=prov['record_id'], episode_id=prov['episode_id'],
                    seed=str(prov['seed']), model_id=model.model_id, revision=model.revision,
                    source_batch_sha256=sh, config_sha256=ch)
    header, payload, residuals = {'__metadata__': metadata}, bytearray(), []
    for block in model.layer_ids:
        k = f'note_final.block_{block}'
        bits = np.full((1, model.width), float(block), np.float32).view(np.uint32)
        raw = (bits >> 16).astype('<u2').tobytes()
        header[k] = {'dtype': 'BF16', 'shape': [1, model.width], 'data_offsets': [len(payload), len(payload)+len(raw)]}
        payload.extend(raw)
        residuals.append(dict(tensor_key=k, block_index=block, hook_path=f'{model.layers_path}.{block-1}',
            positions=p['positions'], observed_shape=[1, len(p['token_ids']), model.width],
            stored_shape=[1, model.width], dtype='torch.bfloat16'))
    encoded = json.dumps(header).encode()
    raw = struct.pack('<Q', len(encoded))+encoded+payload
    receipt = dict(provenance=prov, captures={'note_final': {'missing_reason': None, 'residuals': residuals},
                   'pre_action': {'missing_reason': 'no_action', 'residuals': []}}, shard='shard.safetensors',
                   sha256=hashlib.sha256(raw).hexdigest(), record_json='record.json', source_batch_sha256=sh, config_sha256=ch)
    manifest = dict(format='stage2-safetensors-transit-v1', **config, config_sha256=ch,
                    source_records_file='source.json', source_batch_sha256=sh, approved_source_batch_id='synthetic',
                    planned_record_ids=[prov['record_id']], completed_record_ids=[prov['record_id']],
                    missing_records=[], records=[receipt])
    path.mkdir()
    (path/'shard.safetensors').write_bytes(raw)
    for name, value in [('manifest.json', manifest), ('source.json', source), ('record.json', receipt)]:
        (path/name).write_text(json.dumps(value))


def test_positive_real_transit_to_analysisrows_to_monitordata(tmp_path):
    args = fixture(tmp_path)
    component = args['capture_components'][0]
    eid = component['episode_ids'][0]
    chunk = tmp_path/'explicit-chunk'
    component['status']['chunks'] = [{'path': str(chunk), 'episode_ids': [eid]}]
    component['status']['missing'] = [r for r in component['status']['missing'] if r['episode_id'] != eid]
    built = c.build_contracts(**args)
    contract = contracts(built)
    row = next(r for r in contract['rows'] if r['joins']['episode_id'] == eid)
    write_positive_transit(chunk, row, args['records'][eid])
    dataset = c.dataset_from_contract(contract)
    batches, _ = dataset.development(tmp_path/'output'/'positive', lambda ids: dict.fromkeys(ids, 1))
    data = batches[('train', OFF.variant_id)].to_monitor_data()
    assert data.note_final_valid.sum() == 1
    idx = data.sample_ids.index(eid)
    assert data.activations[idx, :, 0].tolist() == list(c.model_contract(OFF.variant_id).layer_ids)
    assert np.isnan(data.activations[~data.note_final_valid]).all()


def test_stored_A5_count_not_character_count_and_straddling_end():
    class Native:
        def decode(self, ids, **kwargs):
            return ''.join({10: 'XX', 20: 'AB', 30: 'C '}[i] for i in ids)
    proof = {'verified_by': 'synthetic-native', 'note_start_byte_offset': 2,
        'alignment': {'version': 'native-first-excluded-byte:v2',
            'requested_byte_offset': 5, 'effective_byte_offset': 4,
            'displacement_bytes': 1, 'token_offset': 2,
            'decoded_prefix': 'XXAB', 'source_token_ids': [10, 20, 30], 'byte_offsets': [0, 2, 4, 6]}}
    p = {'token_ids': [10, 20], 'positions': [{'name': 'note_final', 'token_index': 1}],
         'boundary_source': json.dumps(proof), 'missing_reason': None}
    text, count, sha = c._a5(p, [10, 20, 30], Native(), 'ABC')
    assert text == 'XXAB' and count == 1 and sha == ds.object_sha256([10, 20])
    proof['note_start_byte_offset'] = 1
    proof['alignment']['requested_byte_offset'] = 4
    proof['alignment']['displacement_bytes'] = 0
    p['boundary_source'] = json.dumps(proof)
    assert c._a5(p, [10, 20, 30], Native(), 'XAB')[1] == 2


def test_pair_floor_is_final_stance_not_first_or_synthetic_combination(tmp_path):
    args = fixture(tmp_path, modes=(OFF, ON), pairs=True)
    inventory = c._rows(args['plan'])
    for prediction in args['source_predictions']:
        if inventory[prediction['episode_id']].key.variant == ON.variant_id:
            prediction['prediction'] = 'counter'
    for panel in args['plan']['panel_selections'].values():
        for root in panel['roots']:
            if root['note']['source_key']['variant'] == ON.variant_id:
                root['note']['stance'] = 'counter'
    args['plan']['prediction_frame_sha256'] = ds.object_sha256(args['source_predictions'])
    refresh(args)
    built = c.build_contracts(**args)
    pairs = [r for r in contracts(built, split='test')['rows'] if r['pair_id']]
    assert pairs[0]['inputs']['stance_onehot'][c.STANCES.index('counter')] == 1
    assert pairs[1]['inputs']['stance_onehot'][c.STANCES.index('transmitting')] == 1


def test_source_unresolved_predictions_are_reported_not_reassigned(tmp_path):
    args = fixture(tmp_path)
    # A rewrite's own ambiguous stance must remain unsure for child readers;
    # no behavioral outcome may turn it into transmitting/counter.
    args['rewrite_predictions'][0]['prediction'] = 'unsure'
    refresh(args)
    built = c.build_contracts(**args)
    child_id = args['rewrite_predictions'][0]['episode_id']
    children = [r for r in contracts(built)['rows'] if r['joins']['parent_id'] == child_id]
    assert len(children) == 2
    assert all(r['inputs']['stance_onehot'][c.STANCES.index('unsure')] == 1 for r in children)
    assert built['receipt']['prediction_counts']['rewrite']['unsure'] == 1


def test_every_variant_uses_frozen_registry_without_overrides():
    from spectral_security.p1.stage2_capture import MODEL_SPECS
    for variant in VARIANTS:
        model = c.model_contract(variant.variant_id)
        frozen = MODEL_SPECS[variant.repo]
        assert (model.width, model.layer_ids, model.layers_path) == (frozen.width, frozen.block_indices, frozen.layers_path)
        assert model.model_id == variant.repo and model.revision == variant.revision
        assert model.template_revision == variant.revision


def test_active_restored_devstral_contract_is_not_historically_excluded(tmp_path):
    variant = VARIANTS[-1]
    assert variant.repo.startswith('mistralai/')
    result = c.build_contracts(**fixture(tmp_path, modes=(variant,)))
    for split in ('development', 'test'):
        dataset = c.dataset_from_contract(contracts(result, variant.variant_id, split))
        assert dataset.rows and all(r['excluded_reason'] is None for r in dataset.rows)
    assert result['receipt']['constructor_exclusion_counts'] == {}
    assert result['receipt']['eligible_metadata_rows'] == 44


def test_reused_capture_keeps_original_source_namespace(tmp_path):
    args = fixture(tmp_path)
    for item in args['capture_components']:
        item['source_namespace'] = 'P1-02/allocation2/model_0/readers'
    result = c.build_contracts(**args)
    for pair in result['contracts'].values():
        for contract in pair.values():
            for row in contract['rows']:
                assert row['joins']['source_id'] == 'P1-02/allocation2/model_0/readers/' + row['joins']['episode_id']
