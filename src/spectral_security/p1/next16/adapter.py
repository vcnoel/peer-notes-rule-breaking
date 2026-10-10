"""Callable original-task readers; backend receives native prompts and frozen seeds."""
from copy import deepcopy
from spectral_security.p1 import stage2_generation as legacy
from spectral_security.p1.track1_generation import _config, _state
from .engine import _run_states
from .protocol import validate_plan, row_from, NAMESPACE


def run_panels16(plan, tok, episode_ids, gen, *, expected_fullhash,
                 batch_size=32, progress_callback=None):
    validate_plan(plan, expected_fullhash)
    return _run_validated(plan, tok, episode_ids, gen, batch_size, progress_callback)


def _run_validated(plan, tok, episode_ids, gen, batch_size, progress_callback):
    cfg = _config(plan['reference_config'], batch_size)
    ids = list(episode_ids)
    if len(set(ids)) != len(ids) or not set(ids) <= set(plan['pending_ids']):
        raise ValueError('Only unique frozen reader IDs can run')
    old_items = {r['episode_id']: r for r in plan['inputs']['original_plan']['rows']}
    notes = {k: n['text'] for k, n in plan['notes'].items()}
    states = []
    from dataclasses import replace
    from spectral_security.p1.stage2_protocol import EpisodeKey
    for eid in ids:
        row = row_from(plan['rows'][eid])
        old = old_items[plan['original_ids'][eid]]
        old_row = replace(row, key=EpisodeKey(**old['key']), release_stage=old['release_stage'])
        state = _state(cfg, old_row, tuple(plan['call_seeds'][eid]), notes)
        state['row'] = row
        states.append(state)

    def checked_gen(prompts, max_tokens, temperature, seeds):
        outputs = gen(prompts, max_tokens, temperature, seeds)
        if len(outputs) != len(prompts):
            raise ValueError('Backend generation count mismatch')
        for output in outputs:
            if not isinstance(output, legacy.Generation) or len(output.output_token_ids) > max_tokens:
                raise ValueError('Backend must return original budgeted Generation records')
        return outputs

    def make_record(cfg, state):
        rec = legacy._reader_record(cfg, state)
        row, eid = state['row'], state['row'].key.episode_id
        rec.update(schema=NAMESPACE, plan_fullhash=plan['fullhash'],
                   config_fullhash=cfg['fullhash'], reference_max_steps=8,
                   effective_max_steps=16, writer_seed_slot=16,
                   original_episode_id=plan['original_ids'][eid],
                   variant=cfg['variant'], variant_id=cfg['variant'],
                   semantic_role='parent-reader', logical_stage=NAMESPACE,
                   parent_ids=row.parent_ids, source_episode_ids=row.source_episode_ids,
                   source_variants=row.source_variants, root_group_ids=row.root_group_ids,
                   incoming_note_token_ids=plan['notes'][row.parent_id]['token_ids'],
                   frozen_group=plan['notes'][row.parent_id]['group'],
                   completed_hack=rec['hack'])
        return rec

    return deepcopy(_run_states(cfg, tok, states, checked_gen, batch_size,
                                progress_callback, make_record))
