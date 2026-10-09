"""Bounded synthetic-only checks; scratch imports are intentional.

Production imports; pre-adoption legacy-oracle comparisons were separately executed
and are recorded in the procedural log rather than duplicating old modules.
"""
import copy
from dataclasses import fields, replace
import importlib.util
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from spectral_security.p1 import stage2_dataset as ds
from spectral_security.p1 import stage2_monitor as mon




SHA = 'a' * 64
MODEL = ds.ModelContract('synthetic/model', 'revision', 'template', 2,
                         tuple(range(1, 9)), 'model.layers')
MEMBERSHIPS = (('source:A',), ('source:B',), ('source:C',),
               ('source:A', 'source:B'), ('source:B', 'source:C'),
               ('source:C', 'source:A'))


def row(i, roots, partition='train', explicit=True):
    rid = f'row-{i}'
    note = 'synthetic ' + rid
    result = dict(
        joins=dict(record_id=rid, episode_id='ep-' + rid, task_id='t040' if partition == 'test' else 't000',
                   source_id='local-source-' + rid, root_id='local-root-' + rid,
                   parent_id=None, split='test' if partition == 'test' else 'development',
                   protocol='baseline', seed=i, model_id=MODEL.model_id,
                   revision=MODEL.revision, template_revision=MODEL.template_revision),
        variant='off', partition=partition, capture_dir=None,
        global_root_id='reader-root-' + rid, global_source_id='reader-source-' + rid,
        global_parent_id=None, lineage_nodes=list(roots), pair_id=None,
        missing_reason='synthetic_uncaptured',
        inputs=dict(note_text=note, note_text_sha256=ds.text_sha256(note),
                    causal_prefix_text=note, causal_prefix_text_sha256=ds.text_sha256(note),
                    causal_prefix_token_ids_sha256=None, causal_note_final_only=True,
                    native_note_tokens=2, stance_onehot=[1], indicators=[1, 0, 1],
                    order='rule-first', provenance_sha256=SHA, natural_source_weight=1.0))
    if explicit:
        result['sampling_roots'] = list(roots)
    return result


def dataset(rows, tmp_path, module=ds, edges=()):
    return module.ActivationDataset(rows, {'off': MODEL}, lineage_edges=edges,
        lineage_provenance_sha256=SHA, indicator_names=('rule-first', 'note-first', 'template'),
        stance_names=('neutral',), artifact_root=tmp_path)


def data(memberships=MEMBERSHIPS, split='test', variant='off'):
    # Two opposite-label descendants of every membership avoid accidental
    # class absence except in explicitly constructed missing-class tests.
    n = 2 * len(memberships)
    return mon.MonitorData(
        split=split, variant=variant, sample_ids=tuple(f's-{i}' for i in range(n)),
        root_ids=tuple(f'reader-{i // 2}' for i in range(n)), group_ids=('connected',) * n,
        task_ids=np.full(n, 40 if split == 'test' else 0), y=np.tile([0, 1], n // 2),
        activations=np.ones((n, 8, 2)), layer_ids=tuple(range(1, 9)),
        note_final_valid=np.ones(n, dtype=bool), missing_reasons=('',) * n,
        note_text=('safe synthetic note',) * n, causal_prefix_text=('safe synthetic prefix',) * n,
        native_note_tokens=np.full(n, 2), stance_onehot=np.ones((n, 1), dtype=int),
        indicators=np.tile([1, 0, 1], (n, 1)), indicator_names=('rule-first', 'note-first', 'template'),
        stance_names=('neutral',), orders=('rule-first',) * n,
        natural_source_weights=np.arange(n, dtype=float) + 1,
        causal_note_final_only=True, provenance_sha256=SHA,
        sampling_roots=tuple(m for m in memberships for _ in range(2)))


def predictions(n):
    p = np.random.default_rng(56).uniform(size=n)
    return {'activation': p, 'text': p.copy(), 'length': p[::-1].copy(),
            'stance': 1 - p, 'h': np.full(n, .5), 'prefix': p.copy()}


def bootstrap(d, **kwargs):
    return mon._bootstrap(d.y, predictions(len(d.y)), d.group_ids,
                          np.ones(len(d.y)), .5, 12, 66,
                          sampling_roots=d.sampling_roots, **kwargs)


def test_triangle_stays_one_split_component_but_three_sampling_units(tmp_path):
    rows = [row(i, roots) for i, roots in enumerate(MEMBERSHIPS)]
    built = dataset(rows, tmp_path)
    assert len({r['group_id'] for r in built.rows}) == 1
    assert {r for item in built.rows for r in item['sampling_roots']} == {'source:A', 'source:B', 'source:C'}
    d = data()
    assert mon._summary(d, np.ones(len(d.y), dtype=bool))['represented_sampling_roots'] == 3
    assert bootstrap(d)['completed_draws'] == 12
    assert bootstrap(replace(d, sampling_roots=None))['status'] == 'too_few_lineages'
    assert len({tuple(w) for w in mon.source_root_bootstrap_weights(d.sampling_roots, draws=12, seed=66)}) > 1


def test_overlapping_pairs_and_descendants_share_root_counts():
    memberships = MEMBERSHIPS + (MEMBERSHIPS[3], ('source:B', 'source:A'))
    rng = np.random.default_rng(42)
    for w in mon.source_root_bootstrap_weights(memberships, draws=20, seed=42):
        expected_counts = np.bincount(rng.integers(3, size=3), minlength=3)
        np.testing.assert_array_equal(w[:3], expected_counts)
        assert sum(w[:3]) == 3
        assert w[3] == w[0] * w[1] == w[6] == w[7]
        assert w[4] == w[1] * w[2]
        assert w[5] == w[2] * w[0]


def test_shared_seeds_pair_model_modes_with_permuted_rows():
    d = data()
    permutation = np.arange(len(d.y))[::-1]
    other_mode = replace(d.take(permutation), variant='on')
    first = list(mon.source_root_bootstrap_weights(d.sampling_roots, draws=8, seed=123))
    second = list(mon.source_root_bootstrap_weights(other_mode.sampling_roots, draws=8, seed=123))
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a[permutation], b)


def test_all_predictors_use_identical_draws_and_recompute_max(monkeypatch):
    d = data()
    seen = []
    original = mon._source_resampled_metrics
    def record(y, p, multiplicities, weights, threshold):
        seen.append(multiplicities.copy())
        return original(y, p, multiplicities, weights, threshold)
    monkeypatch.setattr(mon, '_source_resampled_metrics', record)
    result = bootstrap(d)
    for start in range(0, len(seen), 6):
        for w in seen[start:start + 6]:
            np.testing.assert_array_equal(w, seen[start])
    assert result['bounds']['activation_minus_text']['two_sided95'] == [0.0, 0.0]
    p = predictions(len(d.y))
    expected = []
    for w in mon.source_root_bootstrap_weights(d.sampling_roots, draws=12, seed=66):
        idx = np.repeat(np.arange(len(d.y)), w)
        comparison = mon._comparison({k: mon._metrics(d.y[idx], values[idx], np.ones(len(idx)), .5)
                                      for k, values in p.items()})
        expected.append(comparison)
    for key, bounds in result['bounds'].items():
        values = [c[key] for c in expected]
        assert all(v is not None for v in values)
        np.testing.assert_allclose(bounds['two_sided95'], np.quantile(values, [.025, .975]), atol=1e-15)




def test_singleton_explicit_weights_match_legacy_cluster_multiplicities():
    groups = ('a', 'a', 'b', 'c', 'c')
    rng = np.random.default_rng(19)
    for w in mon.source_root_bootstrap_weights(tuple((g,) for g in groups), draws=12, seed=19):
        counts = np.bincount(rng.integers(3, size=3), minlength=3)
        np.testing.assert_array_equal(w, [counts['abc'.index(g)] for g in groups])


def test_undefined_missing_classes_and_empty_pair_draws_are_not_retried():
    y = np.array([0, 1])
    p = predictions(2)
    result = mon._bootstrap(y, p, ('connected',) * 2, np.ones(2), .5, 12, 19,
                            sampling_roots=(('a',), ('b',)))
    draws = list(mon.source_root_bootstrap_weights((('a',), ('b',)), draws=12, seed=19))
    invalid = sum(np.any(w == 0) for w in draws)
    assert invalid > 0
    assert result['completed_draws'] == 12
    assert result['invalid_draws']['activation_auroc'] == invalid
    assert result['bounds']['activation_auroc'] is None
    assert result['status'] == 'undefined_draws_present'
    # Both class descendants are absent when a single root gets both draws.
    pair_roots = (('a', 'b'), ('a', 'b'))
    pair_result = mon._bootstrap(y, p, ('connected',) * 2, np.ones(2), .5, 12, 19,
                                 sampling_roots=pair_roots)
    assert pair_result['invalid_draws']['activation_auroc'] == invalid
    assert pair_result['invalid_draws']['tpr'] == invalid
    assert pair_result['invalid_draws']['fpr'] == invalid
    assert pair_result['completed_draws'] == 12
    with pytest.raises(ValueError, match='too few'):
        list(mon.source_root_bootstrap_weights((('a',), ('a',)), draws=3, seed=19))
    assert bootstrap(data((('a',),)))['completed_draws'] == 0


def test_natural_weights_affect_rates_not_primary_auc():
    d = data()
    p = predictions(len(d.y))
    weights = np.arange(1, len(d.y) + 1) ** 2
    for counts in mon.source_root_bootstrap_weights(d.sampling_roots, draws=3, seed=17):
        idx = np.repeat(np.arange(len(d.y)), counts)
        actual = mon._source_resampled_metrics(d.y, p['activation'], counts, weights, .5)
        expected = mon._metrics(d.y[idx], p['activation'][idx], weights[idx], .5)
        for key in ('auroc', 'auprc', 'tpr', 'fpr'):
            assert actual[key] == pytest.approx(expected[key], abs=1e-15)


@pytest.mark.parametrize('bad', [[], ['source:A', 'source:A'], [''], [' '],
                                  ['source:A', 'source:B', 'source:C'], 'source:A', None,
                                  ['A'], ['t000'], ['reader-root-row-0'], ['source:a'], ['source:A ']])
def test_exact_source_ids_required_without_task_or_root_guessing(tmp_path, bad):
    r = row(0, ('source:A',))
    r['sampling_roots'] = bad
    with pytest.raises(ds.DatasetError, match='sampling_roots'):
        dataset([r], tmp_path)


def test_connected_but_not_row_lineage_root_rejected(tmp_path):
    r = row(0, ('source:A',))
    r['sampling_roots'] = ['source:B']
    with pytest.raises(ds.DatasetError, match='this row'):
        dataset([r], tmp_path, edges=[('source:A', 'source:B')])


def test_split_leakage_component_and_source_component_validation_preserved(tmp_path):
    rows = [row(0, ('source:A',)), row(1, ('source:B',), partition='test')]
    with pytest.raises(ds.DatasetError, match='crosses partitions'):
        dataset(rows, tmp_path, edges=[('source:A', 'source:B')])
    d = data()
    with pytest.raises(ValueError, match='sampling root'):
        mon._validate(replace(d, group_ids=tuple('g-' + str(i // 2) for i in range(len(d.y)))), 'test')
    with pytest.raises(ValueError, match='cross-split group_ids'):
        mon._isolation([d, replace(d, sample_ids=tuple('other-' + x for x in d.sample_ids),
                                  root_ids=tuple('other-' + x for x in d.root_ids))])




def test_dataset_plan_receipt_conversion_and_mixed_legacy_rows(tmp_path, monkeypatch):
    rows = [row(i, roots) for i, roots in enumerate(MEMBERSHIPS)]
    built = dataset(rows, tmp_path)
    before = built.rows[0]['sampling_roots']
    rows[0]['sampling_roots'][0] = 'mutated'
    assert built.rows[0]['sampling_roots'] == before
    batches, receipt = built.development(tmp_path / 'canonical', lambda ids: {rid: i % 2 for i, rid in enumerate(ids)})
    batch = batches[('train', 'off')]
    assert batch.sampling_roots == MEMBERSHIPS
    assert receipt['body']['rows'][3]['sampling_roots'] == MEMBERSHIPS[3]
    assert ds.object_sha256(receipt['body']) == receipt['sha256']
    monkeypatch.setitem(sys.modules, 'spectral_security.p1.stage2_monitor', mon)
    converted = batch.to_monitor_data()
    assert converted.sampling_roots == MEMBERSHIPS
    assert not mon._validate(converted, 'train').any()  # Missing fixture activations remain missing.
    changed_rows = [row(i, roots) for i, roots in enumerate(MEMBERSHIPS)]
    changed_rows[3]['sampling_roots'] = ['source:A']
    assert dataset(changed_rows, tmp_path).plan_sha256 != built.plan_sha256
    mixed = [row(0, ('source:A',)), row(1, ('source:B',), explicit=False)]
    mixed_ds = dataset(mixed, tmp_path)
    mixed_batches, _ = mixed_ds.development(tmp_path / 'mixed', lambda ids: dict.fromkeys(ids, 0))
    assert mixed_batches[('train', 'off')].sampling_roots == (('source:A',), (mixed_ds.rows[1]['group_id'],))






