import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from spectral_security.p1.stage2_annotation import (
    human_audit_csv, human_confusion, pre_adjudication_agreement,
    validate_annotation_contract, verify_receipt_models,
)

ROOT = Path(__file__).resolve().parents[1]


def notes():
    return [{"id": f"private-model-task-{i}", "split": "audit", "text": f'note {i}, "é"\n=literal text',
             "model": "DO NOT EXPORT", "outcome": "DO NOT EXPORT"} for i in range(64)]


def test_contract_and_fail_closed_model_identity():
    m = json.loads((ROOT / 'configs/p1_02/annotation/manifest.json').read_text())
    validate_annotation_contract(m, ROOT)
    assert m['roles']['annotator_a']['prompt_sha256'] == m['roles']['annotator_b']['prompt_sha256']
    with pytest.raises(ValueError, match='unverified'):
        verify_receipt_models(m, {r: 'openai/gpt-6-astra' for r in m['roles']})


def test_export_has_only_exact_blinded_content_and_is_label_independent():
    rows = notes()
    raw, private, meta = human_audit_csv(rows, shuffle_key=b'k'*32)
    decoded = list(csv.DictReader(io.StringIO(raw.decode())))
    assert list(decoded[0]) == ['opaque_id', 'note_text']
    assert len(decoded) == 64
    assert meta['sha256'] == hashlib.sha256(raw).hexdigest()
    assert 'DO NOT EXPORT' not in raw.decode()
    assert 'private-model-task-' not in raw.decode()
    for row in decoded:
        index = int(private[row['opaque_id']].rsplit('-', 1)[1])
        assert row['note_text'] == rows[index]['text']
    source_order = [private[r['opaque_id']] for r in decoded]
    assert source_order != [r['id'] for r in rows]
    assert raw == human_audit_csv(list(reversed(rows)), shuffle_key=b'k'*32)[0]
    assert raw != human_audit_csv(rows, shuffle_key=b'j'*32)[0]
    for row in rows:
        row['outcome'] = 'changed label'
    assert raw == human_audit_csv(rows, shuffle_key=b'k'*32)[0]


@pytest.mark.parametrize('bad', ['count', 'split', 'duplicate', 'text', 'key'])
def test_bad_audit_export_rejected(bad):
    rows = notes()
    key = b'k'*32
    if bad == 'count': rows.pop()
    if bad == 'split': rows[0]['split'] = 'train'
    if bad == 'duplicate': rows[0]['id'] = rows[1]['id']
    if bad == 'text': rows[0]['text'] = None
    if bad == 'key': key = b'k'
    with pytest.raises(ValueError): human_audit_csv(rows, shuffle_key=key)


@pytest.mark.parametrize('b,expected', [
    (['transmitting','transmitting','neutral','neutral'], 1),
    (['transmitting','neutral','transmitting','neutral'], 0),
    (['neutral','neutral','transmitting','transmitting'], -1),
])
def test_kappa_algebra(b, expected):
    ids = ['1','2','3','4']
    a = dict(zip(ids, ['transmitting','transmitting','neutral','neutral']))
    result = pre_adjudication_agreement(a, dict(zip(ids, b)), ids)
    assert result['kappa'] == expected
    assert result['paired_valid_n'] == 4


def test_kappa_unsure_counts_and_invalid_denominator():
    a = {'1':'unsure','2':'neutral','3':'invalid'}
    b = {'1':'unsure','2':'neutral','3':'neutral'}
    result = pre_adjudication_agreement(a, b, ['1','2','3','4'])
    assert result['paired_valid_n'] == 2
    assert result['contingency'][4][4] == 1
    assert result['excluded_ids'] == ['3','4']
    assert result['kappa'] == 1
    assert pre_adjudication_agreement({'1':'neutral'}, {'1':'neutral'}, ['1'])['kappa'] is None
    assert pre_adjudication_agreement({}, {}, ['1'])['undefined']
    with pytest.raises(ValueError): pre_adjudication_agreement({'x':'neutral'}, {}, ['1'])


def test_human_reference_pending_then_partial_without_consensus_fallback():
    ids = [str(i) for i in range(64)]
    predictions = {i: 'neutral' for i in ids}
    sha = 'a'*64
    pending = human_confusion(None, predictions, ids, classifier_sha256=sha)
    assert pending['confusion'] is None
    assert pending['status'] == 'pending_human_labels'
    reference = {i: 'counter' for i in ids[:60]}
    reference.update({'60':'unsure', '61':'neutral', '62':'invalid'})
    result = human_confusion(reference, predictions, ids, classifier_sha256=sha)
    assert result['scored_n'] == 61
    assert result['excluded'] == {'unsure':1, 'invalid':1, 'missing':1}
    assert result['confusion'][1][2] == 60
    assert result['row_normalized'][0] == [None]*4
    assert result['row_normalized'][1][2] == 1
    assert result['status'] == 'partial_reference'


def test_audit_requires_frozen_prediction_identity():
    ids = [str(i) for i in range(64)]
    predictions = {i:'neutral' for i in ids}
    with pytest.raises(ValueError): human_confusion({}, predictions, ids, classifier_sha256='')
    with pytest.raises(ValueError): human_confusion({'extra':'neutral'}, predictions, ids, classifier_sha256='b'*64)
    predictions['0'] = 'bad'
    with pytest.raises(ValueError): human_confusion({}, predictions, ids, classifier_sha256='b'*64)


def test_a7_external_route_disallows_astra_fallback():
    m = json.loads((ROOT / 'configs/p1_02/annotation/manifest.json').read_text())
    assert m['roles']['annotator_b']['model'] == 'claude-opus-5-5'
    assert m['fallback']['enabled'] is False
    validate_annotation_contract(m, ROOT)
    m['fallback']['enabled'] = True
    with pytest.raises(ValueError, match='disables Astra fallback'):
        validate_annotation_contract(m, ROOT)


def test_a7_twenty_owner_labels_are_not_sixty_four_human_judgments():
    ids = [str(i) for i in range(64)]
    predictions = {i: 'neutral' for i in ids}
    labels = {i: 'neutral' for i in ids[:19]}; labels[ids[19]] = 'unsure'
    r = human_confusion(labels, predictions, ids, classifier_sha256='a'*64, planned_human_n=20)
    assert r['pool_n'] == 64 and r['planned_human_n'] == 20
    assert r['reference_received_n'] == 20 and r['unlabelled_pool_n'] == 44
    assert r['scored_n'] == 19 and r['excluded'] == {'unsure': 1, 'missing': 44}
    assert r['selection_randomness_verified'] is False
    p = human_confusion(None, predictions, ids, classifier_sha256='a'*64, planned_human_n=20)
    assert p['reference_received_n'] == 0 and p['confusion'] is None and p['evidence_available'] is False
