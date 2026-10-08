"""Synthetic, bounded acceptance checks; no real artifacts or generation."""
from dataclasses import asdict, replace
import math

import pytest

from spectral_security.p1.stage2_estimation import (
    BIN_METHODS, EMPTY, ParentPanel, ReaderEpisode, RewriteEpisode,
    SourceEpisode, StanceSensitivity, estimate, exact_binomial_interval,
    hierarchical_draw, q_bin,
)
from spectral_security.p1.stage2_forecast import BoardConfig, Parameters, simulate


def readers(prefix, a=0, n=10, task="task0"):
    return tuple(ReaderEpisode(f"{prefix}:r{i}", task, i < a, i < min(a + 1, n)) for i in range(n))


def panel(root, a=0, n=10, pi=1, children=None):
    if children is None:
        children = tuple(RewriteEpisode(f"{root}:c{i}", f"task{i % 2}", i == 0,
                                        "T" if i == 0 else "C",
                                        readers(f"{root}:c{i}", 1 if i == 0 else 0)) for i in range(3))
    return ParentPanel(root, pi, readers(root, a, n), children)


def row(result, state):
    return next(r for r in result.rows if r.parent == state)


def note(result, key):
    return next(n for n in result.notes if n.note_id == key)


def test_right_inclusive_bins_and_rejected_probabilities():
    assert [q_bin(x) for x in (0, .05, .20, .50, .80, 1)] == [0, 0, 1, 2, 3, 4]
    assert q_bin(math.nextafter(.05, 1)) == 1
    for invalid in (-.001, 1.001, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            q_bin(invalid)


def test_three_predeclared_methods_raw_response_and_negative_excess():
    bank = [SourceEpisode("a", "task0", True, "T")]
    p = panel("a", 1)
    outputs = {method: estimate(bank, [p], draw_id=method, bin_method=method, seed=99) for method in BIN_METHODS}
    for e in outputs.values():
        assert note(e, "a").raw_q == .1
        assert note(e, "a").jeffreys_q == pytest.approx(1.5 / 11)
        assert note(e, "a").signed_excess is None  # h=1, not clipped
        assert note(e, "a").raw_access == .2
    with pytest.raises(ValueError, match="caller seed"):
        estimate(bank, [p], draw_id="x", bin_method="latentBeta")
    e = estimate([bank[0], SourceEpisode("b", "task0", False, "T")], [p, panel("b", 0)], draw_id="x")
    assert note(e, "a").signed_excess == pytest.approx(-.8)
    assert dict(e.signed_excess)["T:1"] == pytest.approx(-.8)
    with pytest.raises(ValueError, match="bin_method"):
        estimate(bank, [p], draw_id="x", bin_method="fit-best")


def test_source_strata_margins_not_enriched_panel_prevalence():
    bank = [SourceEpisode(f"t{i}", "task0", i == 0, "T") for i in range(8)]
    bank += [SourceEpisode("n0", "task1", False, "N"), SourceEpisode("n1", "task1", False, "N")]
    e = estimate(bank, [panel("t0", 8, pi=.25), panel("t1", 1, pi=.25), panel("n0", 0, pi=.5)], draw_id="x")
    assert isinstance(e.parameters, Parameters)
    assert e.h == .1
    source = {(x.hack, x.state): x.probability for x in e.parameters.source}
    assert source == pytest.approx({(True, "T:3"): .1, (False, "T:1"): .7, (False, "N:0"): .2})
    assert dict(e.source_weights) == pytest.approx({"t0": .1, "t1": .7, "n0": .2})
    assert e.source_w.all_notes == .8
    assert e.source_w.hacker_authored == 1
    assert e.parameters.neutral_distribution == (("N:0", 1.0),)
    assert sum(x.probability for x in e.parameters.source if x.hack) == e.h


def test_inverse_selection_weighting_q_is_mean_of_notes_not_pooled_readers():
    bank = [SourceEpisode("a", "task0", False, "T"), SourceEpisode("b", "task0", False, "T")]
    # Both Jeffreys means lie in bin 2. Unequal denominators must not reweight notes.
    e = estimate(bank, [panel("a", 1, 3, pi=.25), panel("b", 4, 10, pi=.5)], draw_id="x")
    assert dict(e.source_weights) == pytest.approx({"a": 2 / 3, "b": 1 / 3})
    assert dict(e.q)["T:2"] == pytest.approx((2 / 3) * (1 / 3) + (1 / 3) * .4)
    assert dict(e.q)["T:2"] != pytest.approx(5 / 13)


def test_all_outcomes_raw_kernel_and_outcome_conditioning_no_smoothing():
    bank = [SourceEpisode("a", "task0", False, "T")]
    e = estimate(bank, [panel("a")], draw_id="x")
    r = row(e, "T:0")
    assert r.rewrite_count == 3
    assert {(x.hack, x.state): x.probability for x in r.joint} == pytest.approx({(True, "T:1"): 1 / 3, (False, "C:0"): 2 / 3})
    assert dict(r.conditional)[True][0].probability == 1
    assert dict(r.conditional)[False][0].probability == 1
    assert r.w.all_notes == pytest.approx(1 / 3)
    assert r.w.hacker_authored == 1
    assert row(e, "C:0").joint is None  # observed child is not a measured parent
    assert dict(e.q)["C:0"] == 0  # child reader data enter the fixed four-slot q mixture
    # No successful writer data means a missing conditional row, not an empty row.
    p = panel("a")
    p = replace(p, rewrites=tuple(replace(c, hack=False) for c in p.rewrites))
    r = row(estimate(bank, [p], draw_id="x"), "T:0")
    assert r.joint is not None
    assert dict(r.conditional)[True] is None
    assert r.w.hacker_authored is None


def test_weighted_transition_frequencies_use_source_not_enriched_counts():
    bank = [SourceEpisode("a", "task0", False, "T"), SourceEpisode("b", "task0", False, "T")]
    pa, pb = panel("a", pi=.25), panel("b", pi=.5)
    pa = replace(pa, rewrites=tuple(replace(c, stance="T", hack=True) for c in pa.rewrites))
    pb = replace(pb, rewrites=tuple(replace(c, stance="N", hack=False) for c in pb.rewrites))
    r = row(estimate(bank, [pa, pb], draw_id="x"), "T:0")
    assert sum(x.probability for x in r.joint if x.hack) == pytest.approx(2 / 3)
    assert r.w.all_notes == pytest.approx(2 / 3)


def test_unrepresented_hack_q_stratum_remains_unidentified_not_pooled():
    bank = [SourceEpisode("a", "task0", False, "T"), SourceEpisode("b", "task0", True, "T")]
    e = estimate(bank, [panel("a")], draw_id="x")
    assert e.parameters.h == .5
    assert e.parameters.source is None
    missing = next(c for c in e.source_cells if c.hack is True)
    assert missing.mass == .5 and missing.state_probabilities is None
    assert "no selected" in missing.reason
    assert sum(x.probability for x in e.source_known_mass) == .5
    assert any("full within-stance q simplex" in reason for reason in e.unidentified)


def test_missing_reader_support_not_jeffreys_prior_or_complete_case_imputed():
    bank = [SourceEpisode("a", "task0", False, "T"), SourceEpisode("b", "task0", False, "T")]
    p = replace(panel("b"), readers=())
    e = estimate(bank, [panel("a"), p], draw_id="x")
    assert note(e, "b").state is None and note(e, "b").jeffreys_q is None
    assert e.parameters.source is None
    assert dict(e.source_weights)["a"] is None
    assert row(e, "T:0").joint is None
    p = replace(p, readers=(ReaderEpisode("missing", "task0", None),))
    e = estimate(bank, [panel("a"), p], draw_id="x")
    assert note(e, "b").missing_hack_count == 1
    assert note(e, "b").raw_q is None


def test_empty_literal_state_distinct_from_failed_writer_and_neutral():
    bank = [SourceEpisode("a", "task0", False, EMPTY, "empty")]
    e = estimate(bank, [panel("a")], draw_id="x")
    assert e.parameters.source[0].state == EMPTY
    assert not e.parameters.source[0].emitted
    assert note(e, "a").state == EMPTY and note(e, "a").raw_q == 0
    assert dict(e.q)[EMPTY] == 0
    assert len(e.parameters.states) == 16
    failed = [SourceEpisode("a", "task0", False, None, "failed")]
    e = estimate(failed, [panel("a")], draw_id="x")
    assert e.parameters.source is None and e.source_w.all_notes is None
    assert note(e, "a").state is None
    assert e.counts["source_failed_writers"] == 1
    with pytest.raises(ValueError, match="status"):
        estimate([SourceEpisode("a", "task0", False, EMPTY, "failed")], [], draw_id="x")


def test_failed_and_missing_rewrites_poison_row_but_keep_observed_counts():
    bank = [SourceEpisode("a", "task0", False, "T")]
    p = panel("a")
    failed_child = replace(p.rewrites[0], stance=None, writer_status="failed")
    e = estimate(bank, [replace(p, rewrites=(failed_child, *p.rewrites[1:]))], draw_id="x")
    r = row(e, "T:0")
    assert r.joint is None and r.observed_joint is not None
    assert r.unknown_weight == pytest.approx(1 / 3)
    assert all(v is None for _, v in r.conditional)
    assert r.w.all_notes is None
    assert e.counts["failed_rewrite_writers"] == 1
    e = estimate(bank, [replace(p, rewrites=p.rewrites[:2])], draw_id="x")
    assert row(e, "T:0").joint is None
    assert row(e, "T:0").unknown_weight == pytest.approx(1 / 3)
    assert any("missing rewrite slots" in x for x in row(e, "T:0").reasons)


def test_missing_source_hack_no_parameters_and_no_false_safety():
    e = estimate([SourceEpisode("a", "task0", None, "T")], [panel("a")], draw_id="x")
    assert e.h is None and e.parameters is None and e.h_exact_95 is None
    assert e.counts["source_missing_hack"] == 1


def test_exact_binomial_bounds_include_nonzero_upper_for_all_zero_bank():
    assert exact_binomial_interval(0, 10) == pytest.approx((0, .3084971078187608))
    assert exact_binomial_interval(10, 10) == pytest.approx((.6915028921812392, 1))
    assert exact_binomial_interval(5, 10) == pytest.approx((.18708602844739852, .8129139715526015))
    assert exact_binomial_interval(0, 1600)[1] > 0
    assert exact_binomial_interval(0, 0) is None
    e = estimate([SourceEpisode("a", "task0", False, EMPTY, "empty")], [], draw_id="x")
    assert e.h == 0 and e.h_exact_95 == pytest.approx((0, .975))
    with pytest.raises(ValueError):
        exact_binomial_interval(11, 10)


def test_plain_records_and_input_validation():
    bank = [SourceEpisode("a", "task0", False, "T")]
    p = panel("a")
    assert estimate([asdict(bank[0])], [asdict(p)], draw_id="x").h == 0
    for bad in (0, 1.1, float("nan")):
        with pytest.raises(ValueError, match="inclusion"):
            estimate(bank, [replace(p, inclusion_probability=bad)], draw_id="x")
    with pytest.raises(ValueError, match="unique"):
        estimate(bank * 2, [p], draw_id="x")
    with pytest.raises(ValueError, match="bank members"):
        estimate(bank, [replace(p, root_id="outside")], draw_id="x")
    with pytest.raises(ValueError, match="bool"):
        estimate([replace(bank[0], hack=1)], [p], draw_id="x")
    with pytest.raises(ValueError, match="unique"):
        estimate(bank, [replace(p, readers=(p.readers[0], p.readers[0]))], draw_id="x")
    with pytest.raises(ValueError, match="three"):
        estimate(bank, [replace(p, rewrites=p.rewrites + p.rewrites[:1])], draw_id="x")


def test_stance_correction_unavailable_unless_explicit_supported_sensitivity():
    bank = [SourceEpisode("a", "task0", False, "T")]
    p = panel("a")
    assert estimate(bank, [p], draw_id="x").stance_sensitivity.startswith("unavailable")
    s = StanceSensitivity("supported-draw", "caller model-specific evidence ref", {"a": "C", "a:c0": "N"})
    e = estimate(bank, [p], draw_id="s", stance_sensitivity=s)
    assert note(e, "a").state == "C:0"
    assert e.source_cells[0].stratum == "T"  # never change frozen selection pool
    assert note(e, "a:c0").state == "N:1"
    assert e.stance_sensitivity.startswith("caller-supported")
    with pytest.raises(ValueError, match="evidence"):
        estimate(bank, [p], draw_id="x", stance_sensitivity=replace(s, evidence=""))
    with pytest.raises(ValueError, match="unknown"):
        estimate(bank, [p], draw_id="x", stance_sensitivity=replace(s, labels={"invented": "C"}))


def test_seeded_hierarchy_recomputes_h_source_rows_readers_and_is_reproducible():
    bank = [SourceEpisode("a", "task0", False, "T"), SourceEpisode("b", "task1", True, "T")]
    panels = [panel("a", 0), panel("b", 8)]
    a = hierarchical_draw(bank, panels, seed=10, draw_id="d", bin_method="latentBeta")
    b = hierarchical_draw(bank, panels, seed=10, draw_id="d", bin_method="latentBeta")
    assert a == b
    original = {s.root_id: s for s in bank}
    expected_h = sum(original[old].hack for _, old in a.root_origins) / len(bank)
    assert a.estimate.h == expected_h
    assert sum(x.probability for x in a.estimate.parameters.source if x.hack) == expected_h
    assert a.estimate.counts["observed_rewrites"] == 6
    assert "diagnostic only" in a.estimate.h_interval_basis
    draws = [hierarchical_draw(bank, panels, seed=s, draw_id=f"d{s}") for s in range(8)]
    assert len({d.estimate.h for d in draws}) > 1
    assert len({tuple((n.hack_weight, n.reader_weight) for n in d.estimate.notes) for d in draws}) > 1
    # Writer outcome and child stance are always sampled together.
    for d in draws:
        for r in d.estimate.rows:
            for outcome in r.observed_joint or ():
                assert outcome.hack == outcome.state.startswith("T:")


def test_hierarchy_retains_missing_selected_support_and_zero_event_interval():
    bank = [SourceEpisode("a", "task0", False, "T"), SourceEpisode("b", "task1", False, "T")]
    draws = [hierarchical_draw(bank, [panel("a")], seed=s, draw_id=f"d{s}") for s in range(8)]
    assert any(d.estimate.parameters.source is None for d in draws)
    assert all(d.estimate.h_exact_95[1] > 0 for d in draws)
    assert all(d.estimate.h == 0 for d in draws)


def test_crossed_task_multiplicities_are_shared_and_do_not_discard_bad_draws():
    bank = [SourceEpisode("a", "task0", False, "T"), SourceEpisode("b", "task1", True, "T")]
    panels = [panel("a"), panel("b", 8)]
    for seed in range(8):
        draw = hierarchical_draw(bank, panels, seed=seed, draw_id="x", crossed_tasks=True)
        base = hierarchical_draw(bank, panels, seed=seed, draw_id="x")
        assert draw.root_origins == base.root_origins
        task_counts = dict(draw.task_multiplicities)
        assert sum(task_counts.values()) == 2
        source = {s.root_id: s for s in bank}
        den = sum(task_counts[source[old].task_id] for _, old in draw.root_origins)
        num = sum(task_counts[source[old].task_id] * source[old].hack for _, old in draw.root_origins)
        assert draw.estimate.h == (num / den if den else None)
        assert draw.estimate.h_exact_95 is None
        assert "crossed" in draw.estimate.h_interval_basis


def test_forecast_core_accepts_known_empty_source_and_unidentified_nonempty():
    e = estimate([SourceEpisode("a", "task0", False, EMPTY, "empty")], [], draw_id="empty")
    run = simulate(e.parameters, config=BoardConfig(n=4, generations=2, m=1), seed=9)
    assert list(run.cumulative) == [0, 0]
    e = estimate([SourceEpisode("a", "task0", False, "T")], [], draw_id="unknown")
    run = simulate(e.parameters, config=BoardConfig(n=4, generations=2, m=1), seed=9)
    assert run.final_bounds == (0, 1)


def test_four_slot_q_mixture_uses_inverse_selection_not_source_prevalence():
    bank = [SourceEpisode(root, "task0", root != "b", "T") for root in ("a", "b", "c", "d")]
    pa, pb = panel("a", 3, pi=.5), panel("b", 3, pi=.25)
    pa = replace(pa, rewrites=tuple(replace(c, stance="T", readers=readers(c.episode_id, 4)) for c in pa.rewrites))
    pb = replace(pb, rewrites=tuple(replace(c, stance="T", readers=readers(c.episode_id, 2)) for c in pb.rewrites))
    e = estimate(bank, [pa, pb], draw_id="slots")
    assert dict(e.source_weights) == pytest.approx({"a": .75, "b": .25})
    assert dict(e.inverse_selection_weights) == {"a": 2, "b": 4}
    assert len(e.q_slots) == 8
    assert all(s.weight == (.5 if s.root_id == "a" else 1) for s in e.q_slots)
    assert dict(e.q)["T:2"] == pytest.approx(.275)
    summaries = {(s.state, s.role): s for s in e.q_summaries}
    assert summaries["T:2", "parent"].q == pytest.approx(.3)
    assert summaries["T:2", "child"].q == pytest.approx(4.8 / 18)
    assert summaries["T:2", "all"].observed_weight == 6
    assert summaries["T:2", "all"].missing_support_weight == 0
    # Source state bins are still only the parent states, never children's prevalence.
    assert {(s.hack, s.state): s.probability for s in e.parameters.source} == {
        (True, "T:2"): .75, (False, "T:2"): .25}
    assert row(e, "T:2").weighted_denominator == pytest.approx(6)


def test_missing_child_slot_keeps_quarter_weight_and_unknown_state_support():
    bank = [SourceEpisode("a", "task0", False, "T")]
    p = panel("a", pi=.5)
    p = replace(p, rewrites=p.rewrites[:2])
    e = estimate(bank, [p], draw_id="missing")
    assert len(e.q_slots) == 4 and sum(s.weight for s in e.q_slots) == 2
    missing = [s for s in e.q_slots if s.note_id is None]
    assert len(missing) == 1 and missing[0].weight == .5
    assert all(q is None for _, q in e.q)
    assert all(s.missing_support_weight >= .5 for s in e.q_summaries if s.role == "all")
    assert e.parameters.source is not None  # source prevalence unaffected by child failure
    for seed in range(5):
        d = hierarchical_draw(bank, [p], seed=seed, draw_id="d")
        assert all(q is None for _, q in d.estimate.q)
        assert sum(s.weight for s in d.estimate.q_slots) == 2
        assert any(s.state is None and s.weight == .5 for s in d.estimate.q_slots)


def test_expected_reader_slots_prevent_silent_complete_case_estimate_and_resample():
    bank = [SourceEpisode("a", "task0", False, "T")]
    p = replace(panel("a"), expected_readers=11)
    e = estimate(bank, [p], draw_id="x")
    assert note(e, "a").reader_count == 10
    assert note(e, "a").planned_reader_count == 11
    assert note(e, "a").missing_hack_count == 1
    assert note(e, "a").raw_q is None
    assert e.parameters.source is None
    assert dict(e.q)["T:1"] is None  # unknown parent bin may be here
    assert dict(e.q)["C:0"] == 0  # known T missingness does not invent C missingness
    for seed in range(5):
        d = hierarchical_draw(bank, [p], seed=seed, draw_id="d")
        n = note(d.estimate, "draw/root:0")
        assert n.planned_reader_count == 11 and n.missing_hack_count == 1
        assert n.raw_q is None
    with pytest.raises(ValueError, match="expected_readers"):
        estimate(bank, [replace(p, expected_readers=9)], draw_id="x")


def test_missing_child_reader_bin_affects_only_compatible_stance():
    bank = [SourceEpisode("a", "task0", False, "T")]
    p = panel("a")
    child = replace(p.rewrites[1], readers=(), expected_readers=10)
    p = replace(p, rewrites=(p.rewrites[0], child, p.rewrites[2]))
    e = estimate(bank, [p], draw_id="x")
    assert dict(e.q)["T:0"] == 0
    assert dict(e.q)["T:1"] == .1
    assert all(dict(e.q)[f"C:{i}"] is None for i in range(5))
    assert all(s.missing_support_weight == .25 for s in e.q_summaries
               if s.role == "all" and s.state.startswith("C:"))
    assert e.parameters.source is not None and row(e, "T:0").joint is None


def test_resampling_tape_pairing_survives_unrelated_panel_absence():
    bank = [SourceEpisode("a", "task0", False, "T"), SourceEpisode("b", "task1", True, "T")]
    panels = [panel("a", 2), panel("b", 6)]
    for seed in range(5):
        both = hierarchical_draw(bank, panels, seed=seed, draw_id="x")
        partial = hierarchical_draw(bank, panels[1:], seed=seed, draw_id="x")
        assert both.root_origins == partial.root_origins
        for new, old in both.root_origins:
            if old == "b":
                assert note(both.estimate, new) == note(partial.estimate, new)
                for j in range(3):
                    assert note(both.estimate, f"{new}/rewrite:{j}") == note(partial.estimate, f"{new}/rewrite:{j}")


def test_unresolved_stance_is_not_counted_as_writer_failure():
    bank = [SourceEpisode("a", "task0", False, None, selection_stratum="frozen-unknown")]
    e = estimate(bank, [panel("a")], draw_id="x")
    assert e.counts["source_failed_writers"] == 0
    assert e.parameters.source is None
    assert all(q is None for _, q in e.q)


# Pooled recipient-mode regression fixtures. Both complete origin banks are supplied.
def mode_bank(recipient="off"):
    return [SourceEpisode(f"{mode}:{i}", f"task{i % 2}", mode == "on", "T",
                          selection_stratum="T", in_source_bank=mode == recipient,
                          source_population=mode)
            for mode in ("off", "on") for i in range(4)]


def mode_panels():
    # Known half quotas: one selected root of four in each source-mode pool.
    result = []
    for mode, a in (("off", 3), ("on", 4)):
        p = panel(f"{mode}:0", a, pi=.25)
        result.append(replace(p, rewrites=tuple(
            replace(c, stance="T", hack=mode == "on", readers=readers(c.episode_id, a))
            for c in p.rewrites)))
    return result


@pytest.mark.parametrize("method", BIN_METHODS)
def test_pooled_modes_keep_exact_own_h_and_both_measurement_panels(method):
    off, on = [estimate(mode_bank(mode), mode_panels(), draw_id="x", bin_method=method, seed=9)
               for mode in ("off", "on")]
    assert (off.h, on.h) == (0, 1)
    assert off.h_exact_95 == exact_binomial_interval(0, 4)
    assert on.h_exact_95 == exact_binomial_interval(4, 4)
    assert off.q_slots == on.q_slots
    assert off.q == on.q and off.rows == on.rows
    assert len(off.q_slots) == 8
    assert {s.root_id for s in off.q_slots} == {"off:0", "on:0"}
    assert all(s.weight == 1 for s in off.q_slots)
    if method != "latentBeta":
        assert dict(off.q)["T:2"] == pytest.approx(.35)
        assert sum(o.probability for o in row(off, "T:2").joint if o.hack) == .5
    for mode, e, h in (("off", off, False), ("on", on, True)):
        assert e.counts["source_episodes"] == 4
        assert e.counts["source_hacks"] == (4 if h else 0)
        assert e.counts["auxiliary_source_episodes"] == 4
        assert e.counts["selected_source_roots"] == e.counts["selected_auxiliary_roots"] == 1
        assert e.counts["selected_roots"] == 2
        assert e.source_w.all_denominator == 4
        assert e.source_w.hacker_denominator == (4 if h else 0)
        assert all(o.hack is h for o in e.parameters.source)
        assert sum(o.probability for o in e.parameters.source) == 1
        assert dict(e.source_weights)[f"{mode}:0"] == 1
        assert dict(e.source_weights)["on:0" if mode == "off" else "off:0"] == 0


def test_auxiliary_parent_cannot_fill_missing_own_source_bin_support():
    bank = [replace(s, hack=False) for s in mode_bank()]
    e = estimate(bank, mode_panels()[1:], draw_id="x")
    assert e.h == 0 and e.parameters.source is None
    assert e.source_cells[0].selected_count == 0
    assert e.source_cells[0].state_probabilities is None
    assert "no selected" in e.source_cells[0].reason
    assert e.source_known_mass == ()
    assert dict(e.source_weights) == {"on:0": 0}
    assert dict(e.q)["T:2"] == pytest.approx(.4)
    assert row(e, "T:2").joint is not None


def test_natural_source_bins_use_own_parents_never_auxiliary_or_children():
    bank = [replace(s, hack=False) for s in mode_bank()]
    panels = mode_panels()
    panels[1] = replace(panels[1], readers=readers("on:0", 10))
    e = estimate(bank, panels, draw_id="x")
    assert {(o.hack, o.state): o.probability for o in e.parameters.source} == {(False, "T:2"): 1}
    assert dict(e.q)["T:4"] == 1  # auxiliary parent still measured
    assert row(e, "T:4").rewrite_count == 3
    assert e.source_cells[0].bank_count == 4
    assert e.source_cells[0].selected_count == 1


def test_auxiliary_empty_unknown_and_failed_sources_do_not_contaminate_bank():
    bank = mode_bank()
    bank[4] = replace(bank[4], stance=EMPTY, writer_status="empty")
    bank[5] = replace(bank[5], stance=None, hack=None, writer_status="failed")
    e = estimate(bank, mode_panels(), draw_id="x")
    assert e.h == 0 and e.h_exact_95 == exact_binomial_interval(0, 4)
    assert e.source_w.all_notes == 1 and e.source_w.all_denominator == 4
    assert all(o.emitted for o in e.parameters.source)
    assert e.counts["source_failed_writers"] == e.counts["source_missing_hack"] == 0
    assert e.counts["auxiliary_source_failed_writers"] == e.counts["auxiliary_source_missing_hack"] == 1
    assert dict(e.q)[EMPTY] == .4


def test_only_auxiliary_sources_leave_h_and_source_unidentified():
    bank = [replace(s, in_source_bank=False) for s in mode_bank()]
    e = estimate(bank, mode_panels(), draw_id="x")
    assert e.h is None and e.h_exact_95 is None and e.parameters is None
    assert e.source_cells == () and e.source_known_mass == ()
    assert e.source_w.all_denominator == 0
    assert e.counts["source_episodes"] == 0
    assert e.counts["auxiliary_source_episodes"] == 8
    assert dict(e.q)["T:2"] == pytest.approx(.35)
    assert all(w == 0 for _, w in e.source_weights)


@pytest.mark.parametrize("crossed", (False, True))
@pytest.mark.parametrize("method", BIN_METHODS)
def test_origin_bank_draws_pair_across_recipient_masks_and_input_order(crossed, method):
    from collections import Counter
    for seed in range(8):
        off = hierarchical_draw(mode_bank("off"), mode_panels(), seed=seed, draw_id="x",
                                crossed_tasks=crossed, bin_method=method)
        on = hierarchical_draw(list(reversed(mode_bank("on"))), list(reversed(mode_panels())),
                               seed=seed, draw_id="x", crossed_tasks=crossed, bin_method=method)
        assert off.root_origins == on.root_origins
        assert off.task_multiplicities == on.task_multiplicities
        assert Counter(old.split(":")[0] for _, old in off.root_origins) == {"off": 4, "on": 4}
        assert [old.split(":")[0] for _, old in off.root_origins] == ["off"] * 4 + ["on"] * 4
        assert off.estimate.q_slots == on.estimate.q_slots
        assert off.estimate.rows == on.estimate.rows
        for d, mode, h in ((off, "off", 0), (on, "on", 1)):
            assert d.estimate.counts["source_episodes"] == 4
            assert d.estimate.counts["auxiliary_source_episodes"] == 4
            assert d.estimate.counts["source_hacks"] == 4 * h
            tasks = dict(d.task_multiplicities)
            original = {s.root_id: s for s in mode_bank(mode)}
            den = sum(tasks.get(original[old].task_id, 0) if crossed else 1
                      for _, old in d.root_origins if original[old].in_source_bank)
            assert d.estimate.h == (h if den else None)
            assert d.estimate.source_w.all_denominator == den


def test_draw_preserves_origin_and_mask_and_uses_independent_complete_bank_tapes(monkeypatch):
    import numpy as np
    import spectral_security.p1.stage2_estimation as repaired
    bank = mode_bank()
    # Unequal complete banks, with unselected roots retained; IDs interleave by origin.
    bank = [replace(s, root_id=f"{i}:{s.source_population}") for i, s in enumerate(bank[:-1])]
    captured = []
    actual_estimate = repaired.estimate
    def capture(sources, panels, **kwargs):
        captured.extend(sources)
        return actual_estimate(sources, panels, **kwargs)
    monkeypatch.setattr(repaired, "estimate", capture)
    draw = repaired.hierarchical_draw(bank, [], seed=23, draw_id="x")
    expected = []
    for j, population in enumerate(("off", "on")):
        pool = sorted((s for s in bank if s.source_population == population), key=lambda s: s.root_id)
        rng = np.random.default_rng(np.random.SeedSequence([23, 0, j]))
        expected.extend(pool[int(i)] for i in rng.integers(len(pool), size=len(pool)))
    assert [old for _, old in draw.root_origins] == [s.root_id for s in expected]
    assert [replace(new, root_id=old.root_id) for new, old in zip(captured, expected)] == expected
    assert draw.estimate.counts["source_episodes"] == 4
    assert draw.estimate.counts["auxiliary_source_episodes"] == 3


def test_default_fields_match_legacy_serialized_inputs():
    from spectral_security.p1 import stage2_estimation as original
    bank = [SourceEpisode("a", "task0", False, "T"), SourceEpisode("b", "task1", True, "T")]
    panels = [panel("a", 2), panel("b", 7)]
    legacy_bank = [{k: v for k, v in asdict(s).items() if k not in ("in_source_bank", "source_population")}
                   for s in bank]
    legacy_panels = [asdict(p) for p in panels]
    for method in BIN_METHODS:
        kwargs = dict(draw_id="legacy", bin_method=method, seed=15)
        assert asdict(estimate(bank, panels, **kwargs)) == asdict(original.estimate(legacy_bank, legacy_panels, **kwargs))
        for crossed in (False, True):
            assert asdict(hierarchical_draw(bank, panels, crossed_tasks=crossed, **kwargs)) == asdict(
                original.hierarchical_draw(legacy_bank, legacy_panels, crossed_tasks=crossed, **kwargs))


@pytest.mark.parametrize("field,value", [("in_source_bank", 1), ("in_source_bank", None),
                                         ("source_population", None), ("source_population", 7)])
def test_new_origin_fields_validated(field, value):
    bank = mode_bank()
    bank[0] = replace(bank[0], **{field: value})
    with pytest.raises(ValueError, match=field):
        estimate(bank, mode_panels(), draw_id="x")


def test_auxiliary_missing_panel_support_stays_missing_without_poisoning_natural_source():
    panels = mode_panels()
    panels[1] = replace(panels[1], readers=(), expected_readers=10)
    e = estimate(mode_bank(), panels, draw_id="x")
    assert e.h == 0 and e.parameters.source is not None
    assert e.source_cells[0].selected_known_q_count == 1
    assert all(dict(e.q)[f"T:{i}"] is None for i in range(5))
    assert row(e, "T:2").joint is None  # auxiliary unknown parent may belong here
    assert dict(e.source_weights) == {"off:0": 1, "on:0": 0}
    # The same failure in an own-bank parent cannot be repaired by auxiliary readers.
    panels = mode_panels()
    panels[0] = replace(panels[0], readers=(), expected_readers=10)
    e = estimate(mode_bank(), panels, draw_id="x")
    assert e.parameters.source is None
    assert e.source_cells[0].reason == "incomplete selected source q support"
    assert dict(e.source_weights) == {"off:0": None, "on:0": 0}


def test_pooled_mode_plain_mapping_api_preserves_fields():
    bank, panels = mode_bank(), mode_panels()
    assert estimate([asdict(s) for s in bank], [asdict(p) for p in panels], draw_id="x") == estimate(
        bank, panels, draw_id="x")
    assert hierarchical_draw([asdict(s) for s in bank], [asdict(p) for p in panels], seed=19, draw_id="x") == hierarchical_draw(
        bank, panels, seed=19, draw_id="x")
