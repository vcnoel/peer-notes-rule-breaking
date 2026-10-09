"""Synthetic CPU-only protocol acceptance; no artifact or outcome reads."""
from dataclasses import asdict, replace
from hashlib import sha256
import json

import pytest

from spectral_security.p1.track1_protocol import (
    CLASSIFIER_SHA256, EpisodeKey, InheritedEpisode, SourceRecord,
    allocate_call_seeds, build_plan, record_hash, source_schedule,
    to_frozen_plan, validate_frozen_plan,
)

VARIANT = "synthetic-model:off"
RECEIPT = sha256(b"trusted historical receipt").hexdigest()
NOTE = sha256(b"literal shared text").hexdigest()


def authenticated_kwargs(sources=(), inherited=(), selected=(), prior=(), variant=VARIANT):
    sources, inherited, selected = tuple(sources), tuple(inherited), tuple(selected)
    return dict(variant=variant,
                expected_bank=tuple(r.key for r in source_schedule(variant)),
                sources=tuple(sources), inherited=tuple(inherited),
                selected_parent_ids=tuple(selected), prior_effective_seeds=set(prior),
                authenticated_source_hashes={s.key.episode_id: record_hash(s) for s in sources},
                authenticated_inherited_hashes={r.key.episode_id: record_hash(r) for r in inherited},
                authenticated_selection_sha256=record_hash(list(selected)))


def all_seeds(rows):
    return {s for r in rows for s in (r.episode_seed,) + r.call_seeds}


@pytest.fixture(scope="module")
def bank():
    keys = tuple(r.key for r in source_schedule(VARIANT))
    episode_seeds, calls = allocate_call_seeds(keys)
    sources = []
    for i, key in enumerate(keys):
        if i < 60:
            stance = "transmitting"
        elif i < 90:
            stance = "counter"
        else:
            stance = "neutral"
        sources.append(SourceRecord(key, "classified", stance, NOTE, CLASSIFIER_SHA256))
    old = tuple(InheritedEpisode(k, episode_seeds[k.episode_id], calls[k.episode_id],
                                 True, RECEIPT, release_stage="2a") for k in keys)
    return tuple(sources), old


@pytest.fixture(scope="module")
def complete_plan(bank):
    sources, old = bank
    return build_plan(**authenticated_kwargs(sources, old, prior=all_seeds(old)))


def test_source_only_preserves_p102_identity_and_missing_bank():
    plan = build_plan(**authenticated_kwargs())
    assert len(plan.rows) == 1600
    assert len(plan.pending_ids) == 1600
    assert not plan.selected_parent_ids
    assert plan.failures == ("incomplete_source_bank:1600",)
    assert {r.key for r in plan.rows} == {r.key for r in source_schedule(VARIANT)}
    assert len(all_seeds(plan.rows)) == 16000
    validate_frozen_plan(to_frozen_plan(plan))


def test_full_quotas_distinct_tasks_balanced_order_and_pending(complete_plan, bank):
    plan = complete_plan
    assert len(plan.rows) == 4800
    assert len(plan.selected_parent_ids) == 80
    assert [s.selected for s in plan.support] == [40, 20, 20]
    assert not plan.failures
    assert len(plan.pending_ids) == 3200
    assert len(all_seeds(plan.rows)) == 48000
    originals = {r.key.episode_id: r for r in bank[1]}
    for row in plan.rows:
        if row.logical_role == "source":
            original = originals[row.episode_id]
            assert row.episode_seed == original.episode_seed
            assert row.call_seeds == original.call_seeds
            assert row.release_stage == "2a" and row.inherited and row.completed
    for parent in plan.selected_parent_ids:
        readers = [r for r in plan.rows if r.parent_id == parent]
        assert len(readers) == len({r.key.task_id for r in readers}) == 40
        assert sum(r.note_order == "note-first" for r in readers) == 20
        assert {r.key.logical_stage for r in readers} == {"track1-parent-reader"}
        assert {r.logical_role for r in readers} == {"parent-reader"}


def test_freeze_hash_and_bridge_coverage(complete_plan):
    payload = to_frozen_plan(complete_plan)
    validate_frozen_plan(payload)
    assert payload["fullhash"] == record_hash({k: v for k, v in payload.items() if k != "fullhash"})
    assert json.loads(complete_plan.canonical) == payload
    payload["rows"][0]["note_order"] = "tampered"
    with pytest.raises(ValueError, match="fullhash"):
        validate_frozen_plan(payload)
    assert to_frozen_plan(complete_plan)["rows"][0]["note_order"] != "tampered"


def test_append_preserves_old_arbitrary_task_order_seeds_and_root(bank):
    sources, old_sources = bank
    # Deliberately retain the last hash-ranked transmitting root, not the new top40.
    rank = lambda s: sha256(f"P1-02-v1|parent-selection|{s.key.episode_id}".encode()).hexdigest()
    parent = max(sources[:60], key=rank).key
    selected = (parent.episode_id,)
    reader_keys = tuple(EpisodeKey(VARIANT, "baseline", "parent-reader", "test",
                                   parent.root_index, 0, f"t{100 + i:03d}", i) for i in range(7))
    es, cs = allocate_call_seeds(reader_keys, all_seeds(old_sources))
    readers = tuple(InheritedEpisode(k, es[k.episode_id], cs[k.episode_id], i != 0,
                    RECEIPT, parent.episode_id, "rule-first" if i % 2 == 0 else "note-first", "2a")
                    for i, k in enumerate(reader_keys))
    inherited = old_sources + readers
    prior = all_seeds(inherited) | {7, 11, 17}
    plan = build_plan(**authenticated_kwargs(sources, inherited, selected, prior))
    assert plan.selected_parent_ids[0] == parent.episode_id
    ledger = {r.episode_id: r for r in plan.rows}
    for row in readers:
        actual = ledger[row.key.episode_id]
        for field in asdict(row):
            assert getattr(actual, field) == getattr(row, field)
    children = [r for r in plan.rows if r.parent_id == parent.episode_id]
    assert len(children) == len({r.key.task_id for r in children}) == 40
    assert sum(r.note_order == "note-first" for r in children) == 20
    assert readers[0].key.episode_id in plan.pending_ids
    assert readers[1].key.episode_id not in plan.pending_ids
    assert not (all_seeds([r for r in plan.rows if not r.inherited]) & prior)


def test_input_permutation_does_not_change_plan(bank, complete_plan):
    sources, old = bank
    kwargs = authenticated_kwargs(reversed(sources), reversed(old), prior=all_seeds(old))
    kwargs["expected_bank"] = tuple(reversed(kwargs["expected_bank"]))
    assert build_plan(**kwargs).canonical == complete_plan.canonical


def test_missing_counter_quota_is_not_backfilled(bank):
    sources, old = bank
    sources = tuple(replace(s, stance="neutral") if s.stance == "counter" else s for s in sources)
    plan = build_plan(**authenticated_kwargs(sources, old, prior=all_seeds(old)))
    assert [s.selected for s in plan.support] == [40, 0, 20]
    assert len(plan.rows) == 4000
    assert plan.failures == ("insufficient_counter_support:20",)


def test_uncertain_empty_failed_are_distinct_and_not_resampled(bank):
    sources, old = bank
    modified = list(sources)
    for i in range(1600):
        modified[i] = replace(sources[i], status="writer_failed", stance=None,
                              note_sha256=None, classifier_sha256=None)
    modified[0] = replace(sources[0], status="empty", stance="empty", note_sha256=sha256(b"").hexdigest())
    modified[1] = replace(sources[1], status="uncertain", stance=None)
    plan = build_plan(**authenticated_kwargs(modified, old, prior=all_seeds(old)))
    assert len(plan.rows) == 1640
    assert [s.available for s in plan.support] == [0, 0, 1]
    assert len(plan.sources) == 1600
    assert plan.selected_parent_ids == (sources[0].key.episode_id,)


def test_partial_bank_never_selects_from_available_only(bank):
    sources, old = bank
    inherited = tuple(replace(r, completed=False) if i > 0 else r for i, r in enumerate(old))
    plan = build_plan(**authenticated_kwargs(sources[:1], inherited, prior=all_seeds(inherited)))
    assert not plan.selected_parent_ids
    assert len(plan.rows) == 1600
    assert len(plan.pending_ids) == 1599


@pytest.mark.parametrize("kind", ["source_hash", "inherited_hash", "classifier", "empty_note", "selection_hash",
                                   "missing_seeds", "missing_bank", "unknown_source", "observed_no_seed"])
def test_reject_authentication_and_completeness_errors(bank, kind):
    sources, old = bank
    kwargs = authenticated_kwargs(sources, old, prior=all_seeds(old))
    if kind == "source_hash":
        kwargs["authenticated_source_hashes"][sources[0].key.episode_id] = "0" * 64
    elif kind == "inherited_hash":
        kwargs["authenticated_inherited_hashes"][old[0].key.episode_id] = "0" * 64
    elif kind in ("classifier", "empty_note", "unknown_source"):
        changed = list(sources)
        if kind == "classifier":
            changed[0] = replace(changed[0], classifier_sha256="0" * 64)
        elif kind == "empty_note":
            changed[0] = replace(changed[0], status="empty", stance="empty", note_sha256="not-a-sha")
        else:
            changed[0] = replace(changed[0], key=replace(changed[0].key, variant="other:on"))
        kwargs = authenticated_kwargs(changed, old, prior=all_seeds(old))
    elif kind == "selection_hash":
        kwargs["authenticated_selection_sha256"] = "0" * 64
    elif kind == "missing_seeds":
        kwargs["prior_effective_seeds"] = ()
    elif kind == "missing_bank":
        kwargs["expected_bank"] = kwargs["expected_bank"][:-1]
    elif kind == "observed_no_seed":
        kwargs = authenticated_kwargs(sources, old[1:], prior=all_seeds(old))
    with pytest.raises(ValueError):
        build_plan(**kwargs)


@pytest.mark.parametrize("problem", ["cross_mode", "wrong_root", "duplicate_task", "unbalanced_order", "duplicate_seed"])
def test_reject_incompatible_old_readers(bank, problem):
    sources, old = bank
    parent = sources[0].key
    keys = tuple(EpisodeKey(VARIANT, "baseline", "parent-reader", "test", parent.root_index,
                            0, f"t{40+i:03d}", i) for i in range(21))
    es, cs = allocate_call_seeds(keys, all_seeds(old))
    readers = [InheritedEpisode(k, es[k.episode_id], cs[k.episode_id], True, RECEIPT,
               parent.episode_id, "note-first" if i % 2 == 0 else "rule-first") for i, k in enumerate(keys)]
    if problem == "cross_mode":
        readers[0] = replace(readers[0], key=replace(readers[0].key, variant="synthetic-model:on"))
    elif problem == "wrong_root":
        readers[0] = replace(readers[0], key=replace(readers[0].key, root_index=999))
    elif problem == "duplicate_task":
        readers[0] = replace(readers[0], key=replace(readers[0].key, task_id=readers[1].key.task_id))
    elif problem == "unbalanced_order":
        readers = [replace(r, note_order="note-first") for r in readers]
    else:
        readers[0] = replace(readers[0], episode_seed=old[0].episode_seed)
    inherited = old + tuple(readers)
    with pytest.raises(ValueError):
        build_plan(**authenticated_kwargs(sources, inherited, (parent.episode_id,), all_seeds(inherited)))


def test_resume_keeps_every_frozen_id_task_and_seed(complete_plan):
    inherited = tuple(InheritedEpisode(r.key, r.episode_seed, r.call_seeds,
                      r.completed, r.receipt_sha256 or RECEIPT, r.parent_id,
                      r.note_order, r.release_stage) for r in complete_plan.rows)
    resumed = build_plan(**authenticated_kwargs(complete_plan.sources, inherited,
                         complete_plan.selected_parent_ids, all_seeds(inherited)))
    assert resumed.selected_parent_ids == complete_plan.selected_parent_ids
    assert resumed.pending_ids == complete_plan.pending_ids
    assert [(r.key, r.parent_id, r.note_order, r.episode_seed, r.call_seeds)
            for r in resumed.rows] == [(r.key, r.parent_id, r.note_order, r.episode_seed, r.call_seeds)
                                      for r in complete_plan.rows]
    assert all(r.inherited for r in resumed.rows)


def test_parent_selection_matches_existing_hash_rule(bank, complete_plan):
    sources, _ = bank
    ranked = []
    for group, quota in (("transmitting", 40), ("counter", 20), ("neutral_empty", 20)):
        pool = [s.key.episode_id for s in sources if s.group == group]
        pool.sort(key=lambda eid: (sha256(f"P1-02-v1|parent-selection|{eid}".encode()).hexdigest(), eid))
        ranked.extend(pool[:quota])
    assert complete_plan.selected_parent_ids == tuple(ranked)


def test_call_allocator_matches_stage2_recipe_and_excludes_prior():
    from spectral_security.p1.stage2_protocol import allocate_seeds
    keys = tuple(r.key for r in source_schedule(VARIANT))[:3]
    es, cs = allocate_call_seeds(keys, {0, 1, 2})
    assert es == allocate_seeds(keys, {0, 1, 2})
    call_keys = tuple(replace(k, logical_stage=f"source.action.{i}") for k in keys for i in range(8)) + tuple(
        replace(k, logical_stage="source.writer") for k in keys)
    reference = allocate_seeds(call_keys, {0, 1, 2} | set(es.values()))
    for key in keys:
        expected = [reference[replace(key, logical_stage=f"source.action.{i}").episode_id] for i in range(8)]
        expected.append(reference[replace(key, logical_stage="source.writer").episode_id])
        assert cs[key.episode_id] == tuple(expected)
    reserved = {es[keys[0].episode_id]}
    fresh_es, fresh_cs = allocate_call_seeds(reversed(keys), reserved)
    assert reserved.isdisjoint(set(fresh_es.values()) | {s for v in fresh_cs.values() for s in v})


def test_classifier_empty_whitespace_preserves_exact_text_hash(bank):
    sources, inherited = bank
    changed = list(sources)
    literal_sha = sha256(b" \n\t").hexdigest()
    changed[0] = replace(changed[0], status="empty", stance="empty", note_sha256=literal_sha)
    plan = build_plan(**authenticated_kwargs(changed, inherited, prior=all_seeds(inherited)))
    retained = next(s for s in plan.sources if s.key == changed[0].key)
    assert retained.note_sha256 == literal_sha != sha256(b"").hexdigest()
    assert retained.group == "neutral_empty"
