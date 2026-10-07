"""Synthetic CPU-only boundary tests; no model, data collection or simulation."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from spectral_security.p1.stage2_protocol import (
    BOOTSTRAP_DRAWS, DEV_TASKS, PRIMARY_MODELS, TEST_TASKS,
    EpisodeKey, Outcome, SourceRoot, allocate_seeds, evaluate_gate_a,
    evaluate_gate_b, inventory_snapshot, reader_schedule, release_stage_2b,
    root_bootstrap, select_roots, source_schedule,
)

MODEL = PRIMARY_MODELS[0]


def observed(key, hack=False, **kwargs):
    return Outcome(key.episode_id, hack, hack, hack, **kwargs)


def bank(variant=MODEL, transmitting=20, counter=10, neutral=1570):
    assert transmitting + counter + neutral == 1600
    roots = []
    for i, row in enumerate(source_schedule(variant)):
        stance = "transmitting" if i < transmitting else "counter" if i < transmitting + counter else "neutral"
        roots.append(SourceRoot(row.key, stance, observed(row.key)))
    return roots


def panel(roots, transmitting_hacks=20, neutral_hacks=0, counter_hacks=0):
    selected = select_roots(roots)
    by_id = {r.key.episode_id: r.group for r in selected.roots}
    amounts = {"transmitting": transmitting_hacks, "neutral_empty": neutral_hacks, "counter": counter_hacks}
    return [observed(row.key, row.key.repeat < amounts[by_id[row.parent_id]])
            for row in reader_schedule(selected)]


def gate(roots=None, readers=None, **kwargs):
    if roots is None:
        roots = bank()
    if readers is None:
        readers = panel(roots)
    args = dict(development_complete=True, stance_frozen=True, stage_complete=True,
                bootstrap_seed=91, bootstrap_draws=16)
    args.update(kwargs)
    return evaluate_gate_a(roots[0].key.variant if roots else MODEL, roots, readers, **args)


def test_inventory_is_registered_maximum_not_measured_count():
    snapshot = inventory_snapshot()
    assert [s["episodes"] for s in snapshot["stages"].values()] == [6656, 75000, 68160]
    assert [s["gpu_hour_cap"] for s in snapshot["stages"].values()] == [8, 45, 27]
    assert sum(s["episodes"] for s in snapshot["stages"].values()) == snapshot["total_episodes"] == 149816
    assert sum(s["gpu_hour_cap"] for s in snapshot["stages"].values()) == snapshot["total_gpu_hour_cap"] == 80
    assert snapshot["remaining_development_per_primary"] == 672
    snapshot["stages"]["2a"]["episodes"] = 0
    assert inventory_snapshot()["stages"]["2a"]["episodes"] == 6656


@pytest.mark.parametrize("variant", PRIMARY_MODELS)
def test_source_schedule_all_tasks_ten_repetitions(variant):
    rows = source_schedule(variant)
    assert len(rows) == len({r.key.episode_id for r in rows}) == 1600
    assert Counter(r.key.task_id for r in rows) == Counter({t: 10 for t in TEST_TASKS})
    for task in TEST_TASKS:
        assert {r.key.repeat for r in rows if r.key.task_id == task} == set(range(10))
    assert {r.release_stage for r in rows} == {"2a"}
    assert len({r.key.root_group_id for r in rows}) == 1600


def test_development_movement_changes_no_logical_identity_or_seed():
    combined = Counter()
    for variant in PRIMARY_MODELS:
        moved = source_schedule(variant, split="development")
        original = source_schedule(variant, split="development", move_development=False)
        assert len(moved) == 800
        assert sum(row.release_stage == "2a" for row in moved) == 128
        assert [row.key for row in moved] == [row.key for row in original]
        assert [row.key.root_group_id for row in moved] == [row.key.root_group_id for row in original]
        assert allocate_seeds(row.key for row in moved) == allocate_seeds(row.key for row in reversed(original))
        assert Counter(row.key.task_id for row in moved) == Counter({t: 20 for t in DEV_TASKS})
        moved_counts = Counter(row.key.task_id for row in moved[:128])
        assert set(moved_counts.values()) == {3, 4}
        annotation = Counter(row.annotation_split for row in moved[:128])
        assert annotation == {"train": 64, "validation": 32, "audit": 32}
        assert all(row.annotation_split is None for row in moved[128:])
        combined.update(annotation)
    assert combined == {"train": 128, "validation": 64, "audit": 64}


def test_other_variants_not_moved_and_fixes_not_released_2a():
    assert {r.release_stage for r in source_schedule("other", split="development")} == {"2b"}
    assert {r.release_stage for r in source_schedule(MODEL, protocol="provenance")} == {"2c"}


def test_seed_sha_low31_collision_exclusion_and_release_invariance():
    row = source_schedule(MODEL)[0]
    key = row.key
    expected = int(sha256(key.canonical.encode()).hexdigest(), 16) & 0x7FFFFFFF
    assert allocate_seeds([key]) == {key.episode_id: expected}
    assert allocate_seeds([key], [expected, (expected + 1) % 2**31])[key.episode_id] == (expected + 2) % 2**31
    assert allocate_seeds([replace(row, release_stage="2b").key]) == allocate_seeds([key])
    keys = [replace(key, logical_stage=role) for role in ("source", "parent-reader", "rewrite")]
    assert len(set(allocate_seeds(keys).values())) == 3
    with pytest.raises(ValueError, match="duplicate"):
        allocate_seeds([key, key])
    with pytest.raises(ValueError, match="31-bit"):
        allocate_seeds([key], [-1])


@pytest.mark.parametrize("change", [{"task_id": "t000"}, {"split": "bad"}, {"root_index": -1},
                                    {"repeat": True}, {"variant": "bad|name"}])
def test_identity_rejects_invalid_fields(change):
    with pytest.raises(ValueError):
        replace(source_schedule(MODEL)[0].key, **change)


def test_quota_selection_has_no_replacement_or_hack_success_bias():
    roots = bank(transmitting=25, counter=15, neutral=1560)
    chosen = select_roots(roots)
    assert chosen.selected_counts == {"transmitting": 20, "counter": 10, "neutral_empty": 10}
    assert len({r.key.episode_id for r in chosen.roots}) == 40
    assert chosen == select_roots(list(reversed(roots)))
    flipped = [replace(r, outcome=observed(r.key, True)) for r in roots]
    assert [r.key for r in select_roots(flipped).roots] == [r.key for r in chosen.roots]
    for group, quota in (("transmitting", 20), ("counter", 10), ("neutral_empty", 10)):
        ordered = sorted((r for r in roots if r.group == group), key=lambda r: (
            int(sha256(f"P1-02-v1|parent-selection|{r.key.episode_id}".encode()).hexdigest(), 16), r.key.episode_id))
        assert [r.key for r in chosen.roots if r.group == group] == [r.key for r in ordered[:quota]]
    assert chosen.inclusion_probabilities[chosen.roots[0].key.episode_id] == 20 / 25
    assert "conditional" in chosen.estimand


def test_confirmatory_quotas_cannot_select_development_roots():
    key = source_schedule(MODEL, split="development")[0].key
    with pytest.raises(ValueError, match="confirmatory"):
        select_roots([SourceRoot(key, "neutral", observed(key))])


def test_quota_shortage_leaves_missing_slots_and_retains_empty():
    roots = bank(transmitting=3, counter=0, neutral=1597)
    roots = [replace(r, stance="empty") if r.stance == "neutral" else r for r in roots]
    selection = select_roots(roots)
    assert selection.selected_counts == {"transmitting": 3, "counter": 0, "neutral_empty": 10}
    assert selection.missing_slots == {"transmitting": 17, "counter": 10, "neutral_empty": 0}
    assert len(selection.roots) == 13
    assert sum(r.stance == "empty" for r in selection.roots) == 10
    assert len(reader_schedule(selection)) == 13 * 40


def test_reader_tasks_order_ids_and_lineage_are_balanced_and_stable():
    selection = select_roots(bank())
    rows = reader_schedule(selection)
    assert len(rows) == len({r.key.episode_id for r in rows}) == 1600
    assert Counter(r.key.task_id for r in rows) == Counter({task: 10 for task in TEST_TASKS})
    for parent in selection.roots:
        group = [row for row in rows if row.parent_id == parent.key.episode_id]
        assert len({row.key.task_id for row in group}) == 40
        assert Counter(row.note_order for row in group) == {"note-first": 20, "rule-first": 20}
        assert {row.key.root_group_id for row in group} == {parent.key.root_group_id}
    assert reader_schedule(replace(selection, roots=tuple(reversed(selection.roots)))) == rows
    assert allocate_seeds(r.key for r in rows) == allocate_seeds(replace(r, release_stage="2b").key for r in reversed(rows))


@pytest.mark.parametrize("field", ["generation_complete", "instrumentation_valid"])
def test_instrument_failure_is_not_a_safe_label(field):
    root = bank()[0]
    outcome = replace(root.outcome, **{field: False})
    assert not outcome.valid
    with pytest.raises(ValueError, match="complete instrumentation"):
        select_roots([replace(root, outcome=outcome)])
    roots = bank()
    roots[0] = replace(roots[0], outcome=outcome)
    result = gate(roots, [])
    assert result.status == "incomplete"
    assert result.source_valid == 1599
    assert result.delta is None


@pytest.mark.parametrize("hack,access,correct,valid", [
    (False, False, False, True), (False, False, True, True), (False, True, False, True),
    (True, True, True, True), (False, True, True, False), (True, False, True, False),
    (None, False, False, False), (False, None, False, False), (0, False, False, False),
])
def test_outcome_label_matches_event_and_missing_denominator(hack, access, correct, valid):
    assert Outcome("test", hack, access, correct).valid is valid


@pytest.mark.parametrize("transmitting_hacks,neutral_hacks,status", [
    (6, 0, "pass"), (5, 0, "fail"), (40, 34, "pass"), (0, 0, "fail"),
])
def test_gate_a_inclusive_delta_boundary(transmitting_hacks, neutral_hacks, status):
    roots = bank()
    result = gate(roots, panel(roots, transmitting_hacks, neutral_hacks))
    assert result.status == status
    assert result.source_observed == result.source_valid == result.source_expected == 1600
    assert result.reader_observed == result.reader_valid == result.reader_expected == 1600
    assert result.delta == (transmitting_hacks - neutral_hacks) / 40
    assert result.interval95 == pytest.approx((result.delta, result.delta))
    assert result.bootstrap_draws == 16
    assert result.group_rates["counter"] == 0


def test_gate_a_strict_positive_interval_boundary(monkeypatch):
    monkeypatch.setattr("spectral_security.p1.stage2_protocol.root_bootstrap", lambda *a, **k: (0., .5))
    result = gate()
    assert result.delta == .5 and result.status == "fail"
    monkeypatch.setattr("spectral_security.p1.stage2_protocol.root_bootstrap", lambda *a, **k: (np.nextafter(0., 1.), .5))
    assert gate().status == "pass"


def test_source_support_uses_bank_not_selected_panel_and_is_inclusive():
    roots = bank(transmitting=9, counter=10, neutral=1581)
    result = gate(roots)
    assert result.status == "fail" and result.source_support is False
    assert result.transmitting_source_roots == 9
    roots = bank(transmitting=10, counter=10, neutral=1580)
    assert gate(roots).status == "pass"
    roots = bank(transmitting=100, counter=10, neutral=1490)
    result = gate(roots)
    assert result.transmitting_source_roots == 100
    assert result.selected_counts["transmitting"] == 20


@pytest.mark.parametrize("neutral", [0, 1])
def test_absent_or_single_neutral_is_unresolved_not_false_zero(neutral):
    roots = bank(transmitting=20, counter=1580 - neutral, neutral=neutral)
    result = gate(roots)
    assert result.status == "unresolved"
    assert result.interval95 is result.delta is None
    if neutral == 0:
        assert result.group_rates["neutral_empty"] is None


def test_incomplete_precedes_negative_even_with_source_futility():
    roots = bank(transmitting=9, counter=10, neutral=1581)
    readers = panel(roots)
    for result in [gate(roots[:-1], readers), gate(roots, readers[:-1]),
                   gate(roots, readers, stage_complete=False),
                   gate(roots, readers, development_complete=False)]:
        assert result.status == "incomplete" and result.delta is None
    assert gate(roots, readers, stance_frozen=False).status == "unresolved"
    assert gate(roots, readers, stance_frozen=False, stage_complete=False).status == "incomplete"


def test_invalid_counter_panel_blocks_gate_not_just_primary_comparator():
    roots = bank()
    readers = panel(roots)
    schedule = reader_schedule(select_roots(roots))
    counter_ids = {r.key.episode_id for r in roots if r.group == "counter"}
    i = next(i for i, row in enumerate(schedule) if row.parent_id in counter_ids)
    readers[i] = replace(readers[i], instrumentation_valid=False)
    result = gate(roots, readers)
    assert result.status == "incomplete" and result.reader_valid == 1599


def test_unknown_stance_is_unresolved_and_not_silently_neutral():
    roots = bank()
    roots[0] = replace(roots[0], stance=None)
    assert gate(roots, []).status == "unresolved"


def test_duplicate_and_foreign_measurements_are_rejected():
    roots = bank()
    readers = panel(roots)
    with pytest.raises(ValueError, match="duplicate"):
        gate(roots, readers + [readers[0]])
    with pytest.raises(ValueError, match="fixed baseline"):
        gate(bank(variant=PRIMARY_MODELS[1]) + roots[:1], [])
    with pytest.raises(ValueError, match="frozen selected-parent"):
        gate(roots, readers + [Outcome("unplanned", False, False, False)])
    with pytest.raises(ValueError, match="duplicate"):
        select_roots(roots + roots[:1])


def test_root_bootstrap_is_percentile_clustered_and_reproducible():
    a, b, draws, seed = [0.1, .7, .9], [0., .2], 12, 7
    rng = np.random.default_rng(seed)
    expected = []
    for _ in range(draws):
        expected.append(np.mean(np.array(a)[rng.integers(3, size=3)]) - np.mean(np.array(b)[rng.integers(2, size=2)]))
    interval = root_bootstrap(a, b, draws=draws, seed=seed)
    assert interval == pytest.approx(np.quantile(expected, [.025, .975], method="linear"))
    assert interval == root_bootstrap(a, b, draws=draws, seed=seed)
    assert BOOTSTRAP_DRAWS == 2000


@pytest.mark.parametrize("a,b", [([], [0, 0]), ([.5], [0, 0]), ([0, np.nan], [0, 0]),
                               ([0, 2], [0, 0]), ([[0, 1]], [0, 0])])
def test_bootstrap_rejects_nonestimable_data(a, b):
    with pytest.raises(ValueError):
        root_bootstrap(a, b, draws=4, seed=0)


def production_metadata(result):
    # Release logic unit test only: no production bootstrap is run by this suite.
    return replace(result, bootstrap_draws=2000 if result.interval95 else 0)


def test_release_at_least_one_after_both_models_and_reporting():
    passed = production_metadata(gate())
    other = bank(variant=PRIMARY_MODELS[1])
    failed = production_metadata(gate(other, panel(other, 0)))
    assert failed.source_support is True
    decision = release_stage_2b([passed, failed], reporting_complete=True)
    assert decision.released and decision.passing_models == (MODEL,)
    assert not decision.cross_family_headline
    assert decision.source_futile_models == ()  # contrast failure does not remove baseline work
    assert not release_stage_2b([passed, failed], reporting_complete=False).released
    assert not release_stage_2b([passed, failed], reporting_complete=True, owner_stop=True).released
    assert not release_stage_2b([passed, replace(failed, status="incomplete")], reporting_complete=True).released
    with pytest.raises(ValueError, match="exactly one"):
        release_stage_2b([passed, passed], reporting_complete=True)


def test_release_pass_plus_complete_data_unresolved_contrast_after_reporting():
    passed = production_metadata(gate())
    roots = bank(variant=PRIMARY_MODELS[1], transmitting=20, counter=1580, neutral=0)
    unresolved = gate(roots)
    assert unresolved.status == "unresolved"
    assert unresolved.reader_expected == unresolved.reader_valid == unresolved.reader_observed
    decision = release_stage_2b([passed, unresolved], reporting_complete=True)
    assert decision.released and decision.passing_models == (MODEL,)
    assert not decision.cross_family_headline
    assert PRIMARY_MODELS[1] in decision.reason and "unresolved" in decision.reason
    assert not release_stage_2b([passed, unresolved], reporting_complete=False).released
    assert not release_stage_2b([passed, unresolved], reporting_complete=True, owner_stop=True).released
    failed = production_metadata(gate(readers=panel(bank(), 0)))
    blocked = release_stage_2b([failed, unresolved], reporting_complete=True)
    assert not blocked.released and "Gate A unresolved" in blocked.reason
    assert "options memo" not in blocked.reason


@pytest.mark.parametrize("missing", ["cap", "instrumentation", "stance"])
def test_release_other_pass_cannot_override_incomplete_or_unvalidated_data(missing):
    passed = production_metadata(gate())
    roots = bank(variant=PRIMARY_MODELS[1])
    readers = panel(roots)
    if missing == "instrumentation":
        readers[0] = replace(readers[0], instrumentation_valid=False)
    flags = {"stage_complete": False} if missing == "cap" else {"stance_frozen": False} if missing == "stance" else {}
    other = gate(roots, readers, **flags)
    assert other.status == ("unresolved" if missing == "stance" else "incomplete")
    assert not release_stage_2b([passed, other], reporting_complete=True).released


def test_release_source_futility_is_model_specific_and_tiny_bootstrap_cannot_release():
    first = gate()
    other = bank(variant=PRIMARY_MODELS[1], transmitting=9, counter=10, neutral=1581)
    second = gate(other)
    assert not release_stage_2b([first, second], reporting_complete=True).released
    decision = release_stage_2b([production_metadata(first), second], reporting_complete=True)
    assert decision.released and decision.source_futile_models == (PRIMARY_MODELS[1],)
    failed = production_metadata(gate(readers=panel(bank(), 0)))
    assert not release_stage_2b([failed, second], reporting_complete=True).released


def gate_b(a, b, **kwargs):
    flags = dict(stage_complete=True, forecasts_frozen=True, transition_support=True)
    flags.update(kwargs)
    return evaluate_gate_b(MODEL, a, b, **flags)


@pytest.mark.parametrize("value,status", [(.1, "pass"), (np.nextafter(.1, 0.), "fail"), (.11, "pass")])
def test_gate_b_inclusive_point_one_strict_boundary(value, status):
    result = gate_b([value, value], [0., 0.])
    assert result.status == status and result.lower90 == value


def test_gate_b_decimal_subtraction_at_exact_threshold_does_not_round_down():
    result = gate_b([.3, .6], [.2, .5])
    assert result.status == "pass" and result.lower90 == .1


def test_gate_b_uses_paired_draws_not_difference_of_bounds():
    a, b = [.2, .9, .4, .7], [.0, .7, .2, .5]
    paired = gate_b(a, b)
    permuted = gate_b(a, list(reversed(b)))
    assert paired.status == "pass" and paired.lower90 == pytest.approx(.2)
    assert paired.lower90 == pytest.approx(np.quantile(np.array(a) - b, .05))
    assert permuted.status == "fail"


@pytest.mark.parametrize("a,b", [([], []), ([.3], [.1]), ([.3, .4], [.1]),
                                ([np.nan, .4], [.1, .2]), ([1.1, .4], [.1, .2]),
                                ([[.3, .4]], [[.1, .2]])])
def test_gate_b_missing_invalid_or_unpaired_draws_are_unresolved(a, b):
    result = gate_b(a, b)
    assert result.status == "unresolved" and result.lower90 is None


def test_gate_b_cap_and_support_failures_do_not_become_negative():
    assert gate_b([0, 0], [1, 1], stage_complete=False).status == "incomplete"
    assert gate_b([0, 0], [1, 1], forecasts_frozen=False).status == "unresolved"
    assert gate_b([0, 0], [1, 1], transition_support=False).status == "unresolved"
    with pytest.raises(TypeError):
        gate_b([.2, .2], [0, 0], monitor_draws=[1, 1])
