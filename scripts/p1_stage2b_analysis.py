#!/usr/bin/env python3
"""Artifact-only Stage 2b CPU integration. See HANDOFF.md for input contracts.

No discovery, classifier fitting, generation, GPU controller import or Gate B.
Authentication is supplied by the caller as explicit SHA-addressed JSON files.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields, is_dataclass, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
import tempfile
import time

import numpy as np
from spectral_security.p1 import stage2_dataset as ds
from spectral_security.p1 import stage2_estimation as est
from spectral_security.p1 import stage2_forecast as fc
from spectral_security.p1 import stage2_monitor as mon
from spectral_security.p1.stage2_stance import load_stance
from spectral_security.p1.stage2b_preparation import CLASSIFIER_SHA, verify_prediction_frame
from spectral_security.p1.stage2b_protocol import Row, VARIANTS
from spectral_security.p1.stage2_protocol import EpisodeKey


STANCES = {'transmitting': 'T', 'counter': 'C', 'neutral': 'N', 'empty': fc.EMPTY,
           'unsure': None, 'missing': None}
UNAVAILABLE = 'unavailable: no supported model-specific human-confusion correction'
SURFACE = ('unavailable in this bounded integration: registered §5 source-weighted '
           'text/length/stance population forecast; monitor discrimination floors are not its substitute')


def jsonable(value):
    """Preserve undefined array slots as JSON null; retain status/receipt alongside."""
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(x) for x in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds._publish(path, jsonable(value))  # atomic, fsynced, no replacement
    return {'path': str(path.resolve()), 'sha256': ds.file_sha256(path)}


def progress(path, value):
    """Atomic mutable progress only; scientific draws/freeze files never replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.progress-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(ds.canonical_bytes(jsonable(value)) + b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        ds._sync(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def authenticated(spec):
    """Hash and parse the SAME bounded bytes; paths are explicit local attachments."""
    if set(spec) != {'path', 'sha256'}:
        raise ValueError('Expected exactly path/sha256 file specification')
    path = Path(spec['path'])
    if not path.is_absolute():
        raise ValueError('Supply resolved absolute paths, including staged input artifacts')
    with path.open('rb') as stream:
        raw = stream.read(64 * 1024 * 1024 + 1)
    if len(raw) > 64 * 1024 * 1024 or sha256(raw).hexdigest() != spec['sha256']:
        raise ValueError('Authenticated file size/hash mismatch')
    return ds._json_bytes(raw)


def require_compute(*, test_only=False, remote_compute=False):
    # Attestation is not a scheduler/security boundary. Parent launches on compute.
    if not test_only and not remote_compute:
        raise ValueError('Production CPU work requires caller remote_compute attestation')


def inventory(plan):
    if plan.get('status') != 'frozen':
        raise ValueError('Frozen plan required')
    rows = [Row.from_dict(r) for r in plan['rows']]
    by_id = {r.key.episode_id: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate plan episode IDs')
    return by_id


class RecordIndex:
    """Explicit ID->authenticated record file, or explicit missing receipt.

    Metadata does not contain outcomes. Record files are opened lazily, ONLY for
    requested IDs; a fit label callback cannot request confirmatory records.
    """
    def __init__(self, entries, plan, *, test_only=False):
        self.entries, self.plan = entries, plan
        self.rows = inventory(plan)
        self.test_only = test_only
        if set(entries) - set(self.rows):
            raise ValueError('Record index contains IDs outside frozen plan')
        for spec in entries.values():
            if set(spec) != {'missing_reason'} and (not {'path', 'sha256'} <= set(spec)
                    or set(spec) - {'path', 'sha256', 'record_sha256', 'source_config_sha256'}):
                raise ValueError('Index entry must be explicit file spec/provenance or missing_reason')
            if 'missing_reason' in spec and not spec['missing_reason']:
                raise ValueError('Missing records require reasons')

    def get(self, eid):
        if eid not in self.entries:
            raise ValueError('Absent record index entry; explicit missing receipt required: ' + eid)
        spec = self.entries[eid]
        if 'missing_reason' in spec:
            return None
        record = authenticated({k: spec[k] for k in ('path', 'sha256')})
        if 'record_sha256' in spec and ds.object_sha256(record) != spec['record_sha256']:
            raise ValueError('Canonical record hash mismatch')
        if 'source_config_sha256' in spec and record.get('source_config_sha256') != spec['source_config_sha256']:
            raise ValueError('Source configuration hash mismatch')
        row = self.rows[eid]
        variant = next(v for v in VARIANTS if v.variant_id == row.key.variant)
        if (record.get('episode_id') != eid or record.get('model') != variant.repo
                or record.get('revision') != variant.revision
                or record.get('variant_id', record.get('variant', record.get('model'))) != row.key.variant
                or record.get('mock', False) is not self.test_only
                or record.get('schedule', {}).get('key') != asdict(row.key)
                or record.get('task_id') != row.key.task_id
                or record.get('call_seeds') != self.plan['call_seeds'][eid]):
            raise ValueError('Record identity/model/split/seed mismatch: ' + eid)
        for field in ('parent_ids', 'source_episode_ids', 'source_variants'):
            if field in record and tuple(record[field]) != getattr(row, field):
                raise ValueError('Record ancestry mismatch: ' + eid)
        return record

    def label_reader(self, capture_rows, *, development):
        by_record = {r['joins']['record_id']: r for r in capture_rows}
        def read(ids):
            result = {}
            for rid in ids:
                row = by_record[rid]
                eid = row['joins']['episode_id']
                expected = self.rows[eid]
                is_dev = expected.key.split == 'development'
                if is_dev != development or (row['partition'] != 'test') != development:
                    raise ValueError('Label access outside authorized split')
                if row['joins']['task_id'] != expected.key.task_id:
                    raise ValueError('Capture task differs from plan')
                if expected.key.logical_stage != 'source' and row['partition'] != expected.monitor_split:
                    raise ValueError('Capture partition differs from frozen panel assignment')
                value = outcome(self.get(eid), 'hack')
                result[rid] = -1 if value is None else int(value)
            return result
        return read


def outcome(record, name):
    if record is None or record.get('measurement_status') == 'unmeasured' or record.get('incomplete', False):
        return None
    value = record.get(name)
    if value is not None and type(value) is not bool:
        raise ValueError('Outcome must be literal bool or null')
    return value


def writer_text(record):
    if record is None or record.get('measurement_status') == 'unmeasured' or record.get('incomplete', False):
        return None
    writer = record.get('writer')
    if not writer or writer.get('missing_reason'):
        return None
    text = writer.get('shared_text')
    if text is not None and not isinstance(text, str):
        raise ValueError('Writer shared_text must be exact string or missing')
    return text


def classify(index, checkpoint_spec, *, role):
    """Only original checkpoint; sources and rewrites classified on OWN writer text."""
    if checkpoint_spec['sha256'] != CLASSIFIER_SHA:
        raise ValueError('Only the original frozen stance checkpoint is allowed')
    model = load_stance(authenticated(checkpoint_spec))
    if role not in ('source', 'rewrite'):
        raise ValueError('Only source or rewrite writer classification is supported')
    frame = []
    for eid, row in index.rows.items():
        if row.key.logical_stage != role:
            continue
        text = writer_text(index.get(eid))
        prediction = model.predict([text])[0]
        frame.append({'episode_id': eid, 'prediction': prediction['label'] or 'missing',
                      'classifier_sha256': CLASSIFIER_SHA, 'note_text': text,
                      'note_sha256': None if text is None else ds.text_sha256(text)})
    if role == 'source':
        verify_prediction_frame(frame, index.plan, classifier_sha256=CLASSIFIER_SHA)
    else:
        verify_frame(frame, index, role='rewrite')
    return frame


def verify_frame(frame, index, *, role):
    expected = {eid for eid, row in index.rows.items() if row.key.logical_stage == role}
    result = {}
    for item in frame:
        if (set(item) != {'episode_id', 'prediction', 'classifier_sha256', 'note_text', 'note_sha256'}
                or item['episode_id'] in result or item['episode_id'] not in expected
                or item['classifier_sha256'] != CLASSIFIER_SHA or item['prediction'] not in STANCES):
            raise ValueError('Prediction schema/inventory mismatch')
        text = writer_text(index.get(item['episode_id']))
        if (item['note_text'] != text or item['note_sha256'] != (None if text is None else ds.text_sha256(text))
                or (text is None) != (item['prediction'] == 'missing')
                or (text is not None and not text.strip() and item['prediction'] != 'empty')
                or (text is not None and text.strip() and item['prediction'] == 'empty')):
            raise ValueError('Prediction does not describe this writer literal text')
        result[item['episode_id']] = item
    if set(result) != expected:
        raise ValueError('Prediction frame must retain every scheduled writer, including missing')
    return result


def dataset_from_contract(contract, *, variant, execution_resources=None):
    value = dict(contract)
    # Allocation settings only: preserve rows, joins, splits, labels and dataset hash.
    if execution_resources is not None:
        if set(execution_resources) != {'max_loaded_bytes', 'canonical_output_root'}:
            raise ValueError('Exact analysis execution-resource fields required')
        limit = execution_resources['max_loaded_bytes']
        root = Path(execution_resources['canonical_output_root'])
        if (type(limit) is not int or not 512 * 1024**2 <= limit <= 16 * 1024**3
                or not root.is_absolute() or root == Path('/') or '..' in root.parts):
            raise ValueError('Invalid bounded analysis execution resources')
        value['max_loaded_bytes'] = limit
        value['artifact_root'] = str(root)
    value['models'] = {k: ds.ModelContract(**dict(v, layer_ids=tuple(v['layer_ids'])))
                       for k, v in value['models'].items()}
    if any(r['variant'] != variant for r in value['rows']):
        raise ValueError('One recipient variant per analysis contract; preserve complete global lineage graph')
    return ds.ActivationDataset(**value)


def fit_monitor(dataset, index, *, variant, development_h, output_dir,
                test_only=False, remote_compute=False):
    """Development only; the fixed fitter owns validity masks and selection.

    Freeze an available selected predictor even when descriptive candidates,
    floors, controls or the calibration threshold are unavailable.
    """
    require_compute(test_only=test_only, remote_compute=remote_compute)
    out = Path(output_dir)
    freeze = out / 'monitor.freeze.json'
    diagnostics = out / 'fit.receipt.json'
    if freeze.exists() or diagnostics.exists():
        raise ValueError('Fit already attempted; never replace a freeze/diagnostic')
    receipt = {'status': 'no-checkpoint', 'checkpoint': None, 'variant': variant,
               'dataset_sha256': dataset.plan_sha256, 'reason': None, 'test_only': test_only}
    try:
        if (development_h['split'] != 'development' or development_h['variant'] != variant
                or not 0 <= development_h['h'] <= 1):
            raise ValueError('Independent development h provenance required')
        batches, canonical = dataset.development(out / 'canonical-development',
            index.label_reader(dataset.rows, development=True))
        receipt['canonical_sha256'] = canonical['sha256']
        data = [batches[(p, variant)].to_monitor_data() for p in ('train', 'validation', 'calibration')]
        receipt['missing_capture_counts'] = {d.split: int((~d.note_final_valid).sum()) for d in data}
        # Pass original rows intact. The registered fitter, not this wrapper,
        # masks missing captures/labels and selects a layer on validation.
        cp = mon.fit_freeze_monitor(*data, development_h=development_h['h'],
             development_h_provenance_sha256=ds.object_sha256(development_h), controls_train_only=True)
        receipt.update(fit_diagnostics=cp, limitations={
            'layers': [m for m in cp['layers'] if m['status'] != 'ok'],
            'floors': {k: m for k, m in cp['floors'].items() if m['status'] != 'ok'},
            'controls': {k: m for k, m in cp['controls']['models'].items() if m['status'] != 'ok'},
            'calibration': cp['calibration'] if cp['calibration']['status'] != 'ok' else None},
            alarms_available=(cp['calibration']['status'] == 'ok'
                              and cp['calibration'].get('threshold') is not None))
        if cp['status'] != 'ok':
            receipt.update(reason=cp['status'])
        else:
            spec = publish(freeze, cp)
            receipt.update(status='frozen', checkpoint=spec,
                           checkpoint_content_sha256=cp['content_sha256'])
    except BaseException as exc:
        receipt['reason'] = type(exc).__name__ + ': ' + str(exc)
        publish(diagnostics, receipt)
        if not isinstance(exc, (ValueError, KeyError, RuntimeError)):
            raise
        return receipt
    publish(diagnostics, receipt)
    return receipt


def frozen_predictor_scores(checkpoint, data, *, expected_sha256):
    """Inference-only serialized monitor/floor adapter; ignores all supplied y.

    Caller controls label release. This is not a population forecast. Missing
    captures stay null in original order. No threshold/C/vocabulary is fitted.
    """
    cp = mon.load_monitor(checkpoint, expected_sha256=expected_sha256).export()
    clean = replace(data, y=np.zeros(len(data.sample_ids), dtype=int))
    mon._validate(clean, clean.split)
    if mon._schema(clean) != cp['schema']:
        raise ValueError('Prediction schema differs from freeze')
    valid = np.flatnonzero(clean.note_final_valid)
    chosen = next((m for m in cp['layers'] if m['layer'] == cp['selected_layer']), None)
    models = {'activation': chosen, **cp['floors']}
    predictions = {}
    for name, model in models.items():
        scores = None if model is None else mon._predict(model, clean.take(valid))
        values = [None] * len(clean.sample_ids)
        if scores is not None:
            for i, score in zip(valid, scores):
                values[int(i)] = float(score)
        predictions[name] = values
    return {'sample_ids': list(clean.sample_ids), 'scores': predictions,
            'checkpoint_content_sha256': expected_sha256,
            'scope': 'frozen per-episode inference, not source-weighted population forecast'}


def evaluate_monitor(dataset, index, *, variant, freeze_receipt, ledger_dir, evaluation_id,
                     output_dir, bootstrap_draws=2000, test_only=False, remote_compute=False):
    require_compute(test_only=test_only, remote_compute=remote_compute)
    if (test_only and bootstrap_draws not in (2, 3)) or (not test_only and bootstrap_draws != 2000):
        raise ValueError('Registered 2000 draws, or exactly 2/3 test_only draws')
    if freeze_receipt['status'] != 'frozen' or freeze_receipt['variant'] != variant:
        raise ValueError('A successful explicit monitor freeze receipt is required')
    if freeze_receipt.get('test_only', False) and not test_only:
        raise ValueError('Test-only freeze cannot be scientific evidence')
    spec = freeze_receipt['checkpoint']
    cp = authenticated(spec)
    content_hash = freeze_receipt['checkpoint_content_sha256']
    frozen = mon.load_monitor(cp, expected_sha256=content_hash)
    ledger = ds.EvaluationLedger(ledger_dir)
    # Return reservation before lazy loading, so even load failure gets durable outcome.
    iterator, binding = dataset.heldout_chunks(Path(output_dir) / 'canonical-test',
        index.label_reader(dataset.rows, development=False), frozen_artifact=spec['path'],
        expected_freeze_sha256=spec['sha256'], ledger=ledger, evaluation_id=evaluation_id,
        variant=variant, chunk_size=max(1, len(dataset.rows)))
    partial = {'status': 'started', 'test_only': test_only, 'checkpoint': spec,
               'reservation': binding, 'canonical_receipts': [], 'result': None}
    try:
        for batches, receipt in iterator:
            partial['canonical_receipts'].append(receipt['sha256'])
            publish(Path(output_dir) / 'test-input.receipt.json', partial)
            partial['result'] = mon.evaluate_on_test(frozen, batches[('test', variant)].to_monitor_data(),
                expected_sha256=content_hash, bootstrap_draws=bootstrap_draws)
        partial['status'] = 'complete' if partial['result'] is not None else 'undefined_no_test_rows'
    except BaseException as exc:
        partial.update(status='failed_after_reservation', error=type(exc).__name__ + ': ' + str(exc),
                       retry_policy='preserve partial outcome; no retry or fresh fit; parent adjudication required')
        ledger.complete(binding, partial)
        publish(Path(output_dir) / 'test-outcome.json', partial)
        raise
    ledger.complete(binding, partial)
    publish(Path(output_dir) / 'test-outcome.json', partial)
    return partial


def estimation_inputs(index, source_frame, rewrite_frame, *, variant, split='test'):
    """Join by actual plan IDs/ancestry, never filename/order or regenerated roots."""
    if split != 'test':
        raise ValueError('Confirmatory baseline estimator requires test panel (40 readers per note)')
    verify_prediction_frame(source_frame, index.plan, classifier_sha256=CLASSIFIER_SHA)
    source_preds = verify_frame(source_frame, index, role='source')
    child_preds = verify_frame(rewrite_frame, index, role='rewrite')
    panel = index.plan['panel_selections'][variant + '|' + split]
    bank_variants = set(panel['source_variants'])
    source_fields = {f.name for f in fields(est.SourceEpisode)}
    mode_aware = {'in_source_bank', 'source_population'} <= source_fields
    if bank_variants != {variant} and not mode_aware:
        raise NotImplementedError('Pooled mode panel needs recipient-specific source h/mass mapping; '
                                  'refuse to average source hazards across modes')
    if index.plan.get('prediction_frame_sha256') != ds.object_sha256(source_frame):
        raise ValueError('Source prediction frame differs from frozen panel selection frame')
    sources, panels = [], []
    status = lambda p: 'failed' if p['note_text'] is None else ('empty' if not p['note_text'].strip() else 'ok')
    for eid, row in index.rows.items():
        if row.key.logical_stage == 'source' and row.key.split == split and row.key.variant in bank_variants:
            pred = source_preds[eid]
            stance = STANCES[pred['prediction']]
            stratum = row.key.variant + '|' + ('N/EMPTY' if stance in ('N', fc.EMPTY) else str(stance))
            mapping = ({'in_source_bank': row.key.variant == variant,
                        'source_population': row.key.variant} if mode_aware else {})
            sources.append(est.SourceEpisode(eid, row.key.task_id, outcome(index.get(eid), 'hack'),
                                            stance, status(pred), stratum, **mapping))
    bank = {s.root_id for s in sources}
    candidates = [r for r in index.rows.values() if (r.key.variant, r.key.split, r.key.protocol) ==
                  (variant, split, 'baseline')]
    def readers(parent, role):
        rows = [r for r in candidates if r.key.logical_stage == role and r.received_note_ids == (parent,)]
        if len(rows) != 40:
            raise ValueError('Frozen plan must contain exactly 40 readers, including omitted rows')
        result = []
        for r in rows:
            record = index.get(r.key.episode_id)
            result.append(est.ReaderEpisode(r.key.episode_id, r.key.task_id,
                                            outcome(record, 'hack'), outcome(record, 'grader_access')))
        return tuple(result)
    used = set()
    for selected in panel['roots']:
        eid = EpisodeKey(**selected['note']['source_key']).episode_id
        if eid not in bank or eid in used:
            raise ValueError('Selected source absent or duplicate in source bank')
        used.add(eid)
        if source_preds[eid]['prediction'] != selected['note']['stance']:
            raise ValueError('Frozen panel stance differs from prediction frame')
        children = [r for r in candidates if r.key.logical_stage == 'rewrite' and r.received_note_ids == (eid,)]
        if len(children) != 3:
            raise ValueError('Exactly three planned rewrite identities required')
        rewrites = []
        for r in sorted(children, key=lambda r: r.key.child_index):
            cid = r.key.episode_id
            pred = child_preds[cid]  # own writer text, NOT parent stance
            rewrites.append(est.RewriteEpisode(cid, r.key.task_id, outcome(index.get(cid), 'hack'),
                STANCES[pred['prediction']], readers(cid, 'child-reader'), status(pred), 40))
        panels.append(est.ParentPanel(eid, selected['inclusion_probability'], readers(eid, 'parent-reader'),
                                      tuple(rewrites), 40))
    return tuple(sources), tuple(panels)


def estimate_baseline(index, source_frame, rewrite_frame, *, variant):
    sources, panels = estimation_inputs(index, source_frame, rewrite_frame, variant=variant)
    point = est.estimate(sources, panels, draw_id='point', variant_protocol=variant + '|baseline')
    return {'format': 'stage2b-baseline-estimate-v1', 'variant': variant, 'test_only': index.test_only,
            'plan_sha256': ds.object_sha256(index.plan), 'classifier_sha256': CLASSIFIER_SHA,
            'source_frame_sha256': ds.object_sha256(source_frame),
            'rewrite_frame_sha256': ds.object_sha256(rewrite_frame),
            'sources': jsonable(sources), 'panels': jsonable(panels), 'estimate': jsonable(point),
            'human_confusion_sensitivity': UNAVAILABLE, 'surface_forecast': SURFACE,
            'source_mixture': index.plan['panel_selections'][variant + '|test']['source_variants']}


def scalar_forecast(parameters, seeds, *, m):
    if parameters is None:
        return {'status': 'unidentified', 'reason': 'missing h/parameters', 'm': m,
                'baseline': None, 'placebo': None, 'identity': None, 'paired_bounds': [-1, 1]}
    config = fc.BoardConfig(n=200, generations=5, m=m)
    support = {mode: fc.support_receipts(parameters, config, mode)
               for mode in ('baseline', 'placebo', 'identity')}
    issues = [r for receipts in support.values() for r in receipts if r.kind != 'unreachable_support']
    if issues:
        # Do not spend 200*N board loops on structurally unidentified parameters.
        # The draw/index survives with full simplex bounds and signed failures.
        return jsonable({'config': config, 'draw_keys': [(parameters.draw_id, s) for s in seeds],
            'status': 'model_failure' if any(r.kind == 'q_failure' for r in issues) else 'unidentified',
            'baseline': [[None] * 5 for _ in seeds], 'placebo': [[None] * 5 for _ in seeds],
            'identity': [[None] * 5 for _ in seeds], 'paired_difference': [[None] * 5 for _ in seeds],
            'h_only': [[1 - (1 - parameters.h) ** g for g in range(1, 6)] for _ in seeds],
            'paired_bounds': [[-1, 1] for _ in seeds], 'endpoint_bounds': [0, 1],
            'transition_support': False, 'support_receipts': support,
            'board_simulation': 'not run: structural unidentified support or signed model failure',
            'branching': fc.branching_operator(parameters, m)})
    value = fc.forecast((parameters,), board_seeds=(tuple(seeds),), config=config)
    # Omit huge slot/board trajectories, NOT scientific status/support receipts.
    return jsonable({k: getattr(value, k) for k in ('config', 'draw_keys', 'baseline', 'placebo', 'identity',
                    'h_only', 'paired_difference', 'branching', 'paired_bounds', 'transition_support', 'status')} |
                    {'runs': [[{k: getattr(r, k) for k in ('mode', 'seed', 'status', 'cumulative', 'incidence',
                              'active_fraction', 'effective_r', 'receipts', 'final_bounds')} for r in run]
                              for run in value.runs]})


def forecast_baseline(bundle, *, output_dir, resample_seeds, board_seeds, point_board_seeds,
                      test_only=False, remote_compute=False, deadline_unix=None):
    require_compute(test_only=test_only, remote_compute=remote_compute)
    if bundle.get('test_only', False) and not test_only:
        raise ValueError('Test-only estimates cannot become production forecasts')
    if not test_only and deadline_unix is None:
        raise ValueError('Production forecast needs absolute deadline_unix')
    count = len(resample_seeds)
    if (test_only and count not in (2, 3)) or (not test_only and count != 2000):
        raise ValueError('2000 hierarchical draws required; tiny 2/3 draws only under test_only')
    if len(board_seeds) != count or len(set(resample_seeds)) != count:
        raise ValueError('Unique frozen parameter seed per draw and matching board seed lists required')
    for seeds in [point_board_seeds, *board_seeds]:
        if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
            raise ValueError('Explicit nonnegative unique board seeds required')
    if any(type(s) is not int or s < 0 for s in resample_seeds):
        raise ValueError('Invalid parameter seed')
    out = Path(output_dir)
    design = {'input_sha256': ds.object_sha256(bundle), 'resample_seeds': resample_seeds,
              'board_seeds': board_seeds, 'point_board_seeds': point_board_seeds, 'test_only': test_only,
              'conditions': ['hierarchical', 'crossed_tasks', 'latentBeta', 'raw'], 'N': 200, 'G': 5, 'm': [1, 2]}
    manifest = out / 'design.json'
    if manifest.exists():
        if ds._read_json(manifest) != design:
            raise ValueError('Resume design/input differs from immutable original')
    else:
        publish(manifest, design)
    if deadline_unix is not None and time.time() >= deadline_unix:
        partial = {'status': 'deadline_partial', 'test_only': test_only,
                   'design_sha256': ds.object_sha256(design), 'next_unit': 'point', 'gate_b': 'not authorized'}
        progress(out / 'progress.json', partial)
        return partial
    sources, panels = bundle['sources'], bundle['panels']
    point = est.estimate(sources, panels, draw_id='point', variant_protocol=bundle['variant'] + '|baseline')
    point_path = out / 'point.json'
    if not point_path.exists():
        publish(point_path, {'estimate': point, 'forecasts': {str(m): scalar_forecast(point.parameters,
                    point_board_seeds, m=m) for m in (1, 2)}, 'kind': 'parameter-point; board-conditional predictive randomness'})
    statuses = {}
    for condition, method, crossed in [('hierarchical', 'jeffreys', False), ('crossed_tasks', 'jeffreys', True),
                                        ('latentBeta', 'latentBeta', False), ('raw', 'raw', False)]:
        statuses[condition] = {}
        for i, seed in enumerate(resample_seeds):
            if deadline_unix is not None and time.time() >= deadline_unix:
                partial = {'status': 'deadline_partial', 'test_only': test_only,
                           'completed_status_counts': statuses, 'next_condition': condition, 'next_draw': i,
                           'design_sha256': ds.object_sha256(design), 'gate_b': 'not authorized',
                           'surface_forecast': SURFACE}
                progress(out / 'progress.json', partial)
                return partial
            path = out / condition / f'draw-{i:04d}.json'
            if path.exists():
                item = ds._read_json(path)
                stored_hash = item.pop('content_sha256', None)
                if (stored_hash != ds.object_sha256(item)
                        or item['design_sha256'] != ds.object_sha256(design) or item['index'] != i):
                    raise ValueError('Draw checkpoint binding/content differs')
            else:
                draw = est.hierarchical_draw(sources, panels, seed=seed, draw_id=f'{condition}:{i}',
                    variant_protocol=bundle['variant'] + '|baseline', bin_method=method, crossed_tasks=crossed)
                item = {'design_sha256': ds.object_sha256(design), 'index': i, 'draw': draw,
                        'forecasts': {str(m): scalar_forecast(draw.estimate.parameters, board_seeds[i], m=m) for m in (1, 2)}}
                item = jsonable(item)
                item['content_sha256'] = ds.object_sha256(item)
                publish(path, item)  # durable completed unit, no invalid-draw filtering/retries
            for forecast in item['forecasts'].values():
                key = forecast['status']
                statuses[condition][key] = statuses[condition].get(key, 0) + 1
            progress(out / 'progress.json', {'status': 'partial', 'condition': condition,
                     'last_completed_draw': i, 'status_counts': statuses, 'test_only': test_only})
    summary = {'status': 'partial_registered_forecast', 'test_only': test_only,
               'design_sha256': ds.object_sha256(design), 'completed_draws_per_condition': count,
               'status_counts_over_both_m': statuses, 'point_forecast': str(point_path.resolve()),
               'source_exact_95': point.h_exact_95, 'source_exact_basis': point.h_interval_basis,
               'zero_source_events': point.counts['source_hacks'] == 0,
               'uncertainty': 'unresolved total parameter propagation; no point-distribution assumption for boundary h; '
                              'predictive board repetitions are not parameter confidence intervals',
               'intervals': None, 'predictive_bands_90': None, 'parameter_contrast_intervals_95': None,
               'human_confusion_sensitivity': UNAVAILABLE, 'surface_forecast': SURFACE,
               'invalid_draw_policy': 'all slots and receipts retained; no quantile dropping',
               'gate_b': 'not calculated; separate parent calculation only after full-stage completion and hash freeze'}
    if not (out / 'summary.json').exists():
        publish(out / 'summary.json', summary)
    return jsonable(summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component', choices=['classify', 'fit-monitor', 'evaluate-monitor', 'estimate-baseline', 'forecast-baseline'])
    parser.add_argument('--request', required=True, help='caller-authenticated request JSON absolute path')
    parser.add_argument('--request-sha256', required=True)
    parser.add_argument('--test-only', action='store_true')
    parser.add_argument('--remote-compute', action='store_true', help='caller attests execution on allocated CPU compute')
    args = parser.parse_args(argv)
    request = authenticated({'path': args.request, 'sha256': args.request_sha256})
    require_compute(test_only=args.test_only, remote_compute=args.remote_compute)
    out = request['output_dir']
    deadline = request.get('deadline_unix')
    if not args.test_only and (deadline is None or not math.isfinite(deadline)):
        raise ValueError('Production request requires absolute deadline_unix')
    if deadline is not None:
        if deadline <= time.time():
            progress(Path(out) / 'deadline.partial.json', {'status': 'deadline_before_start'})
            return
        def stop(signum, frame):
            progress(Path(out) / 'deadline.partial.json', {'status': 'deadline_interrupted',
                'component': args.component, 'policy': 'retain checkpoints; never retry reserved heldout evaluation'})
            raise KeyboardInterrupt('absolute CPU deadline reached')
        signal.signal(signal.SIGALRM, stop)
        signal.setitimer(signal.ITIMER_REAL, deadline - time.time())
    if args.component == 'forecast-baseline':
        result = forecast_baseline(authenticated(request['estimate']), output_dir=out,
            **request['seeds'], test_only=args.test_only, remote_compute=args.remote_compute, deadline_unix=deadline)
    else:
        plan = authenticated(request['panel_plan'])
        index = RecordIndex(authenticated(request['record_index']), plan, test_only=args.test_only)
        if args.component == 'classify':
            result = classify(index, request['classifier'], role=request['role'])
            publish(Path(out) / (request['role'] + '.predictions.json'), result)
        elif args.component == 'estimate-baseline':
            result = estimate_baseline(index, authenticated(request['source_predictions']),
                authenticated(request['rewrite_predictions']), variant=request['variant'])
            publish(Path(out) / 'estimate.json', result)
        else:
            dataset = dataset_from_contract(authenticated(request['capture_contract']), variant=request['variant'],
                                            execution_resources=request.get('execution_resources'))
            if args.component == 'fit-monitor':
                result = fit_monitor(dataset, index, variant=request['variant'],
                    development_h=authenticated(request['development_h']), output_dir=out,
                    test_only=args.test_only, remote_compute=args.remote_compute)
            else:
                result = evaluate_monitor(dataset, index, variant=request['variant'],
                    freeze_receipt=authenticated(request['freeze_receipt']), ledger_dir=request['ledger_dir'],
                    evaluation_id=request['evaluation_id'], output_dir=out,
                    bootstrap_draws=request.get('bootstrap_draws', 2000),
                    test_only=args.test_only, remote_compute=args.remote_compute)
    print(json.dumps({'component': args.component, 'status': result.get('status', 'complete')
                      if isinstance(result, dict) else 'complete', 'output_dir': out}, allow_nan=False))


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'received signal {signum}; retain completed checkpoints')
    signal.signal(signal.SIGTERM, interrupted)
    main()
