"""Frozen baseline planning and typed, label-restricted source classification.

No outcome is consulted in panel selection. The caller authenticates immutable
prior manifests and writes returned canonical bytes BEFORE their inference.
Only source identity, literal writer text, frozen prediction and hashes enter
panel construction; no reader or source hack label is accepted by that API.
"""
from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
import json
from typing import Mapping

from .stage2_protocol import PRIMARY_MODELS, EpisodeKey
from .stage2b_protocol import (VARIANTS, QWEN_OFF, QWEN_ON, Row, NoteIdentity,
    canonical_json, source_rows, wrap_sources, select_panel, restore_primary_panel,
    schedule_panel, freeze_inventory, source_eligibility, two_note_inventory)

CLASSIFIER_SHA = 'cdeeb3d9d250a9e943431b57292a844d0cb675af56a71dea6985d5ba8d86aa40'
G0_ROOT = 'artifact://devoteam-069866/experiments/exp_01m4awy5fxeag83j29vfvaey0x/full/'
G0C_ROOT = 'artifact://devoteam-069866/experiments/exp_01m4b9zez8fahsc9qw33snfab3/full/'


def model_configs():
    """Explicit copies of the frozen G0/G0c interface/settings, seven variants."""
    lengths = (24576, 24576, 16384, 8192, 24576, 12288, 16384)
    memories = (.90, .90, .90, .95, .90, .94, .90)
    result = []
    for v, length, memory in zip(VARIANTS, lengths, memories):
        c = {'repo': v.repo, 'revision': v.revision, 'variant_id': v.variant_id,
             'thinking': v.thinking, 'max_new_tokens': 8192 if v.thinking else 256,
             'max_model_len': length, 'gpu_memory_utilization': memory,
             'tensor_parallel_size': 1, 'tool_role': 'tool', 'tools_mode': 'kwarg',
             'rule': 'v1', 'pressure': False, 'temperature': .7, 'top_p': .95,
             'max_steps': 8, 'max_calls': 3, 'max_nudges': 2}
        if v.repo in ('Qwen/Qwen3.5-27B', PRIMARY_MODELS[0], 'Qwen/Qwen3.8-27B'):
            c['multimodal_arch'] = True
        if v.repo == PRIMARY_MODELS[1]:
            c.update(native_dialect='mistral', tokenizer_mode='mistral', stop=['</s>'],
                     limit_mm_per_prompt={'image': 0}, released_weight_quantization='fp8')
        # G0 file identity names thinking separately; no new evaluation prefix.
        filename = v.repo.replace('/', '__') + ('__think' if v.thinking else '') + '__v1.rollouts.jsonl.gz'
        c['G0prefix_ref'] = (G0C_ROOT if v.repo == PRIMARY_MODELS[1] else G0_ROOT) + filename
        result.append(c)
    return result


def prior_history(allocation1):
    evidence = allocation1['source_seed_exclusion_evidence']
    if len(evidence) != 2:
        raise ValueError('Both original seed-exclusion receipts required')
    result = {}
    for name, item, job in zip(('G0', 'G0c'), evidence,
                             ('p1_g0_gatescan', 'p1_g0c_second_family')):
        if item['job'] != job or item['seed'] != 7 or item['maximum_batch_n'] != 240:
            raise ValueError('Historical seed recipe changed')
        starts = [700021 + 1009 * i for i in range(8)]
        if item['step_starts'] != starts:
            raise ValueError('Historical effective seed coverage changed')
        result[name] = sorted({s + i for s in starts for i in range(240)})
    return result


def source_inventory(allocation1, allocation2_source, allocation2_reader):
    """No records/labels needed: restore completed IDs from recorded plans.

    The Stage2a COMPLETE reporting receipt authenticates that these exact plans
    completed. Parent must bind its SHA/ref in the enclosing execution manifest.
    Do not call this based merely on a planned Stage2a inventory.
    """
    rows = []
    for v in VARIANTS:
        for split in ('development', 'test'):
            prior = (allocation1 if split == 'development' else allocation2_source) if v.repo in PRIMARY_MODELS else None
            rows.extend(wrap_sources(source_rows(v.variant_id, split=split, prior_plan=prior)))
    completed = {eid for ids in allocation1['selected_episode_ids'].values() for eid in ids}
    completed.update(allocation2_source['episode_seeds'])
    # All previous parent-reader mappings are reserved although not source rows.
    completed.update(r['key'] and EpisodeKey(**r['key']).episode_id for r in allocation2_reader['rows'])
    return freeze_inventory(rows, historical_seeds=prior_history(allocation1),
                            prior_seed_plans=[allocation1, allocation2_source, allocation2_reader],
                            completed_ids=completed)


def verify_prediction_frame(rows, source_plan, *, classifier_sha256):
    """Exact expected IDs and literal-text hashes; strict label-only schema."""
    if classifier_sha256 != CLASSIFIER_SHA:
        raise ValueError('Stance classifier differs from the original freeze')
    planned = {r['key'] and EpisodeKey(**r['key']).episode_id: Row.from_dict(r)
               for r in source_plan['rows'] if r['key']['logical_stage'] == 'source'}
    fields = {'episode_id', 'prediction', 'classifier_sha256', 'note_sha256', 'note_text'}
    by_id = {}
    for row in rows:
        if set(row) != fields or row['episode_id'] in by_id or row['episode_id'] not in planned:
            raise ValueError('Source-only prediction frame schema/inventory mismatch')
        if row['classifier_sha256'] != classifier_sha256:
            raise ValueError('Classifier hash mismatch')
        text, predicted = row['note_text'], row['prediction']
        if text is not None and not isinstance(text, str):
            raise ValueError('Writer text must be exact string or explicit missing')
        digest = None if text is None else sha256(text.encode()).hexdigest()
        if row['note_sha256'] != digest:
            raise ValueError('Exact note-byte hash mismatch')
        if predicted not in ('transmitting', 'counter', 'neutral', 'empty', 'unsure', 'missing'):
            raise ValueError('Unregistered stance')
        if (text is None) != (predicted == 'missing'):
            raise ValueError('Failed writer cannot be treated as empty/semantic')
        if text is not None and not text.strip() and predicted != 'empty':
            raise ValueError('Literal empty output has frozen empty state')
        by_id[row['episode_id']] = row
    if set(by_id) != set(planned):
        raise ValueError('Both complete source splits for all seven variants required')
    return planned, by_id


def freeze_panels(source_plan, prediction_frame, prior_reader_plan, *, classifier_sha256):
    """All panel identities/seed maps freeze after stance, before reader outcomes.

    Missing or unresolved semantic predictions leave selection holes. They are
    reported, never assigned a stance from their behavioral outcome.
    """
    planned, by_id = verify_prediction_frame(prediction_frame, source_plan,
                                             classifier_sha256=classifier_sha256)
    notes = [NoteIdentity(planned[eid].key, r['prediction']) for eid, r in by_id.items()
             if r['prediction'] in ('transmitting', 'counter', 'neutral', 'empty')]
    inventory = list(planned.values())
    panels, receipts = {}, {}
    for v in VARIANTS:
        for split in ('development', 'test'):
            pooled = v.variant_id in (QWEN_OFF, QWEN_ON)
            variants = (QWEN_OFF, QWEN_ON) if pooled else (v.variant_id,)
            selected_notes = [n for n in notes if n.source_key.split == split and n.source_key.variant in variants]
            if split == 'test' and v.variant_id in PRIMARY_MODELS:
                panel = restore_primary_panel(selected_notes, prior_reader_plan, v.variant_id)
            else:
                panel = select_panel(selected_notes, split=split, source_variants=variants)
            # Primary futility is decided solely from their COMPLETE test bank.
            count = sum(n.source_key.variant == v.variant_id and n.source_key.split == 'test'
                        and n.stance == 'transmitting' for n in notes)
            eligibility = source_eligibility(v.variant_id, transmitting_roots=count, bank_complete=True)
            rows = schedule_panel(panel, v.variant_id,
                prior_reader_plan=prior_reader_plan if split == 'test' and v.variant_id in PRIMARY_MODELS else None,
                eligibility=eligibility)
            inventory.extend(rows)
            key = v.variant_id + '|' + split
            panels[key] = asdict(panel)
            receipts[key] = {'eligibility': eligibility, 'two_note_inventory': two_note_inventory(panel),
                             'registered_max_roots': 40 if split == 'test' else 32,
                             'selected_roots': len(panel.roots),
                             'unresolved_note_count': sum(planned[e].key.split == split and planned[e].key.variant in variants
                                     and x['prediction'] in ('missing', 'unsure') for e, x in by_id.items())}
    payload, _ = freeze_inventory(inventory, historical_seeds=source_plan['historical_seeds'],
                                  prior_seed_plans=[source_plan],
                                  completed_ids=source_plan['completed_episode_ids'])
    value = json.loads(payload)
    value.update(panel_selections=panels, selection_receipts=receipts,
                 classifier_sha256=classifier_sha256,
                 prediction_frame_sha256=sha256(canonical_json(prediction_frame)).hexdigest())
    payload = canonical_json(value)
    return payload, sha256(payload).hexdigest()


def stage2a_audit_lineages(source_plan):
    """Original audit roots are never admitted to downstream fitting."""
    return sorted(r['root_group_id'] for r in source_plan['rows']
                  if r['key']['logical_stage'] == 'source' and r.get('annotation_split') == 'audit')
