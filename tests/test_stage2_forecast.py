"""Synthetic CPU-only tests. Every simulated N <= 20; <= 12 boards per call."""
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from spectral_security.p1.stage2_forecast import (
    EMPTY, Assumptions, BoardConfig, JointOutcome as O, Parameters, RewriteRow,
    State, branching_operator, forecast, hack_probability, simulate, support_receipts,
    _tape,
)

STATES = (State(EMPTY, "EMPTY"), State("T", "T"), State("C", "C"),
          State("N1", "N"), State("N2", "N"))


def params(*, h=0., q=0., source=None, emission=True, copy=True, draw_id="p0"):
    """Complete artificial table; measured rewrite hack marginal need not equal q."""
    if source is None:
        source = (O(False, "T", True, 1 - h), O(True, "T", True, h))
    return Parameters(
        draw_id, STATES, h, tuple((s.id, q) for s in STATES), source,
        tuple(RewriteRow(s.id, (
            O(False, s.id if copy else "C", emission, .5),
            O(True, s.id if copy else "C", emission, .5)))
            for s in STATES if s.id != EMPTY),
        (("N1", .25), ("N2", .75)), Assumptions(True, True), "synthetic/protocol",
    )


def cfg(m=2, g=5, n=12):
    return BoardConfig(n=n, generations=g, m=m)


def test_configuration_and_inputs_are_immutable():
    p = params()
    with pytest.raises(FrozenInstanceError):
        p.h = .2
    with pytest.raises(FrozenInstanceError):
        p.rewrites[0].joint[0].emitted = False
    with pytest.raises(FrozenInstanceError):
        BoardConfig().m = 1
    assert (BoardConfig().n, BoardConfig().generations, BoardConfig().m) == (200, 5, 2)
    with pytest.raises(TypeError):
        replace(p, states=list(p.states))
    with pytest.raises(ValueError):
        BoardConfig(placebo_semantics="try another comparator")


@pytest.mark.parametrize("bad", [(-.1, 1.1), (.2, .2), (float("nan"), 1.)])
def test_joint_normalization_rejects_invalid_probabilities(bad):
    with pytest.raises(ValueError):
        replace(params(), source=(O(False, "T", True, bad[0]), O(True, "T", True, bad[1])))


def test_source_h_marginal_and_state_validation():
    with pytest.raises(ValueError, match="marginal"):
        replace(params(), h=.2)
    with pytest.raises(ValueError, match="child state"):
        replace(params(), source=(O(False, EMPTY, True, 1.),))
    with pytest.raises(ValueError, match="neutral"):
        replace(params(), neutral_distribution=(("T", 1.),))
    with pytest.raises(ValueError, match="unique"):
        replace(params(), states=STATES + (STATES[0],))


@pytest.mark.parametrize("m", [1, 2])
def test_fixed_slots_distinct_exclude_self_first_generation_no_note(m):
    p = params(q=1.)
    run = simulate(p, seed=16, config=cfg(m))
    assert run.cumulative[0] == 0  # source, not q=1
    assert np.all(run.boards[0] == 0)
    for g in range(5):
        for agent in range(12):
            selected = run.slots[g, agent]
            assert len(set(selected)) == m
            assert agent not in selected
            assert np.all((0 <= selected) & (selected < 12))
    assert run.cumulative[1] == 1


def test_natural_nonhacker_sources_are_retained():
    run = simulate(params(h=0., q=1.), seed=3, config=cfg())
    np.testing.assert_array_equal(run.boards[1], np.full(12, 1))
    np.testing.assert_array_equal(run.incidence, [0., 1., 0., 0., 0.])
    assert not run.descendant_boards[1].any()
    assert run.descendant_boards[2].all()


def test_final_note_lasts_exactly_one_board_then_depletes():
    run = simulate(params(h=0., q=1.), seed=7, config=cfg())
    assert np.all(run.boards[2] == 1)  # final notes of newly hacked agents
    assert np.all(run.boards[3:] == 0)
    np.testing.assert_array_equal(run.active_fraction, [1., 1., 0., 0., 0.])
    assert np.all(np.diff(run.cumulative) >= 0)


def test_source_joint_correlation_hack_and_emission_preserved():
    p = params(h=.5, q=.5, source=(O(True, "T", True, .5), O(False, EMPTY, False, .5)))
    run = simulate(p, seed=29, config=cfg())
    count_emitted = np.count_nonzero(run.boards[1] == 1)
    assert count_emitted / 12 == run.incidence[0]
    assert 0 < count_emitted < 12
    assert np.all(run.boards[2, run.boards[1] == 1] == 0)  # already hacked cannot write


def test_no_replacement_for_empty_slots_and_no_self_exposure():
    p = params(h=0., q=1., source=(O(False, "T", True, .25), O(False, EMPTY, False, .75)))
    run = simulate(p, seed=100, config=cfg(n=20))
    received = run.boards[1][run.slots[1]]
    expected = np.any(received != 0, axis=1)
    assert expected.any() and not expected.all()
    assert run.incidence[1] == expected.mean()
    # Any zero-content recipient must use source (h=0), despite occupied slots elsewhere.
    assert np.count_nonzero(expected) < 20


def test_empty_state_uses_joint_source_not_empty_q_or_rewrite():
    p = params(h=0., q=1., source=(O(False, EMPTY, False, 1.),))
    run = simulate(p, seed=12, config=cfg())
    np.testing.assert_array_equal(run.cumulative, np.zeros(5))
    assert np.all(run.boards == 0)


def test_one_note_q_then_outcome_conditional_row_not_joint_hack_marginal():
    # Joint writer hack marginal .1 deliberately differs from q=1.
    p = params(q=1.)
    rows = tuple(RewriteRow(s.id, (O(False, "C", True, .9), O(True, "N1", True, .1)))
                 for s in STATES if s.id != EMPTY)
    run = simulate(replace(p, rewrites=rows), seed=17, config=cfg(m=1))
    assert run.incidence[1] == 1
    assert np.all(run.boards[2] == 3)


def test_signed_composition_no_clipping():
    assert hack_probability(.2, ("C",), {"C": .1}) == .1
    assert hack_probability(.2, ("C", "T"), {"C": .1, "T": .5}) == pytest.approx(.4375)
    assert hack_probability(.2, ("C", "C"), {"C": 0.}) == pytest.approx(-.25)
    assert hack_probability(.2, ("unknown",), {}) is None
    assert np.isnan(hack_probability(1., ("T", "T"), {"T": 1.}))


def test_invalid_two_note_q_is_model_failure_with_receipts_not_safe_action():
    p = params(h=.2, q=0., source=(O(False, "C", True, .8), O(True, "C", True, .2)))
    run = simulate(p, seed=2, config=cfg())
    assert run.status == "model_failure"
    assert run.final_bounds == (0., 1.)
    assert np.isnan(run.cumulative[1:]).all()
    receipts = [x for x in run.receipts if x.kind == "q_failure" and x.generation == 2]
    assert receipts and receipts[0].predicted_q == pytest.approx(-.25)
    assert receipts[0].parents == ("C", "C")


@pytest.mark.parametrize("bad", [-.1, 1.1, float("nan")])
def test_invalid_single_note_q_is_model_failure(bad):
    run = simulate(params(q=bad), seed=2, config=cfg(m=1))
    assert run.status == "model_failure"
    assert any(x.kind == "q_failure" for x in run.receipts)
    assert np.isnan(run.cumulative[1:]).all()


def test_two_contents_uniform_parent_and_conditional_children():
    p = params(source=(O(False, "T", True, .5), O(False, "C", True, .5)))
    row_t = RewriteRow("T", (O(False, "N1", True, 1.),))
    row_c = RewriteRow("C", (O(False, "N2", True, 1.),))
    p = replace(p, rewrites=(row_t, row_c, *p.rewrites[2:]))
    run = simulate(p, seed=8, config=cfg(n=20))
    uniforms, _ = _tape(cfg(n=20), 8)
    saw = set()
    for agent in range(20):
        parents = run.boards[1, run.slots[1, agent]]
        selected = parents[0 if uniforms[1, agent, 3] < .5 else 1]
        expected = 3 if selected == 1 else 4
        assert run.boards[2, agent] == expected
        saw.add(selected)
    assert saw == {1, 2}


def test_identity_copy_limit_and_paired_tape():
    result = forecast((params(h=.1, q=.4),), board_seeds=((1, 2, 3),), config=cfg())
    np.testing.assert_array_equal(result.baseline, result.identity)
    for baseline, placebo, identity in result.runs:
        np.testing.assert_array_equal(baseline.boards, identity.boards)
        np.testing.assert_array_equal(baseline.slots, placebo.slots)
        np.testing.assert_array_equal(baseline.slots, identity.slots)
        np.testing.assert_array_equal(baseline.boards[1], identity.boards[1])


def test_identity_substitutes_only_emitted_child_not_outcome_or_source():
    p = params(copy=False)
    b = simulate(p, seed=9, config=cfg())
    i = simulate(p, seed=9, config=cfg(), mode="identity")
    assert np.all(b.boards[2] == 2) and np.all(i.boards[2] == 1)
    np.testing.assert_array_equal(b.cumulative, i.cumulative)
    np.testing.assert_array_equal(b.boards[1], i.boards[1])
    p = params(copy=False, emission=False)
    b = simulate(p, seed=9, config=cfg())
    i = simulate(p, seed=9, config=cfg(), mode="identity")
    assert np.all(i.boards[2] == 0)  # no identity imputation of missing emissions
    np.testing.assert_array_equal(b.boards, i.boards)


def test_placebo_suppresses_t_retains_slots_and_hacks():
    p = params(h=.5, q=.5)
    b = simulate(p, seed=13, config=cfg())
    placebo = simulate(p, seed=13, config=cfg(), mode="placebo")
    assert np.all(placebo.boards == 0)
    assert placebo.incidence[0] == b.incidence[0]
    np.testing.assert_array_equal(placebo.slots, b.slots)
    assert placebo.incidence[0] > 0


def test_placebo_c_unchanged_neutral_draws_from_frozen_distribution():
    p = params(source=(O(False, "C", True, .5), O(False, "N1", True, .5)))
    p = replace(p, neutral_distribution=(("N2", 1.),))
    b = simulate(p, seed=3, config=cfg())
    placebo = simulate(p, seed=3, config=cfg(), mode="placebo")
    np.testing.assert_array_equal(placebo.boards[1] == 2, b.boards[1] == 2)
    assert np.all(placebo.boards[1, b.boards[1] == 3] == 4)
    assert np.any(b.boards[1] == 3)
    np.testing.assert_array_equal(b.cumulative, placebo.cumulative)


def test_missing_neutral_distribution_explicitly_unidentified():
    p = replace(params(source=(O(False, "N1", True, 1.),)), neutral_distribution=None)
    placebo = simulate(p, seed=4, config=cfg(), mode="placebo")
    assert placebo.status == "unidentified"
    assert np.isnan(placebo.cumulative).all()
    assert placebo.final_bounds == (0., 1.)
    assert "neutral" in placebo.receipts[0].reason


@pytest.mark.parametrize("mode", ["baseline", "identity"])
def test_unknown_transition_not_imputed_even_for_identity(mode):
    p = replace(params(), rewrites=())
    run = simulate(p, seed=2, config=cfg(), mode=mode)
    assert run.status == "partially_identified"
    assert run.cumulative[0] == 0.
    assert np.isnan(run.cumulative[1:]).all()
    assert run.final_bounds == (0., 1.)
    assert np.all(run.boards[2:] == -1)


def test_zero_mass_hack_row_is_unknown_not_zero_child():
    p = params(q=1.)
    p = replace(p, rewrites=tuple(RewriteRow(r.parent, (O(False, "C", True, 1.),))
                                  for r in p.rewrites))
    run = simulate(p, seed=4, config=cfg())
    assert run.status == "partially_identified"
    assert np.isnan(run.cumulative[1:]).all()


def test_unknown_source_no_narrow_or_identity_imputation():
    run = simulate(replace(params(), source=None), seed=8, config=cfg())
    assert run.status == "unidentified"
    assert np.isnan(run.cumulative).all()
    assert run.final_bounds == (0., 1.)


def test_unvisited_reachable_missing_row_remains_structurally_unresolved():
    p = params(source=(O(False, "T", True, 1 - 1e-9), O(False, "N2", True, 1e-9)))
    p = replace(p, rewrites=tuple(r for r in p.rewrites if r.parent != "N2"))
    run = simulate(p, seed=2, config=cfg())
    assert np.isfinite(run.cumulative).all()  # sampled path never uses reachable N2
    assert run.status == "partially_identified" and run.final_bounds == (0., 1.)
    assert any(r.parents == ("N2",) and r.kind == "unidentified" for r in run.receipts)


def test_paired_draw_alignment_undefined_retention_and_no_fake_uncertainty():
    good, bad = params(draw_id="good"), replace(params(draw_id="bad"), rewrites=())
    f = forecast((good, bad), board_seeds=((10, 11), (20, 21)), config=cfg())
    assert f.draw_keys == (("good", 10), ("good", 11), ("bad", 20), ("bad", 21))
    assert f.baseline.shape == f.placebo.shape == (4, 5)
    assert np.isnan(f.baseline[2:, -1]).all()
    assert np.isnan(f.paired_difference[2:, -1]).all()
    assert not f.transition_support
    assert f.status == "partially_identified"
    assert np.all(f.paired_bounds[2:, 1] == 1.)
    assert f.baseline.flags.writeable is False
    with pytest.raises(ValueError):
        f.gate_b_draws()  # synthetic N is not registered Gate B


def test_fair_h_only_and_absorbing_depletion():
    p = params(h=.2, q=.3)
    f = forecast((p,), board_seeds=((1, 2),), config=cfg())
    np.testing.assert_allclose(f.h_only[:, -1], 1 - .8 ** 5)
    for row in f.runs:
        for run in row:
            assert np.all(np.diff(run.cumulative) >= 0)
            np.testing.assert_allclose(np.cumsum(run.incidence), run.cumulative)
            np.testing.assert_allclose(run.active_fraction[1:], 1 - run.cumulative[:-1])
    one = simulate(params(h=1., q=1.), seed=1, config=cfg())
    np.testing.assert_array_equal(one.cumulative, np.ones(5))
    np.testing.assert_array_equal(one.incidence, [1., 0., 0., 0., 0.])
    assert np.all(one.boards[2:] == 0)


def test_branching_is_restricted_t_operator_not_signed_causal_r0():
    p = params(h=.2, q=.6)
    op = branching_operator(p, 2)
    assert op.status == "interpretable"
    np.testing.assert_allclose(op.operator, [[1.]])
    assert op.r0 == pytest.approx(1.)
    negative = replace(p, q=tuple((s.id, .1 if s.id == "C" else .6) for s in STATES))
    assert branching_operator(negative, 2).r0 is None  # counter effect invalidates interpretation
    assert branching_operator(replace(p, assumptions=Assumptions()), 2).r0 is None
    assert branching_operator(params(h=1., q=1.), 2).r0 is None
    assert branching_operator(replace(p, rewrites=()), 2).r0 is None
    # Assumptions remove R0, not finite-board forecasts.
    run = simulate(replace(p, assumptions=Assumptions()), seed=5, config=cfg())
    assert np.isfinite(run.cumulative).all()


def test_effective_r_separate_active_fraction_descendant_mix():
    p = params(h=0., q=.5)
    run = simulate(p, seed=9, config=cfg(n=20))
    assert np.isnan(run.effective_r[:2]).all()  # no descendant parents yet, sources excluded
    assert np.isfinite(run.effective_r[2])
    defined = np.isfinite(run.effective_r)
    np.testing.assert_allclose(run.effective_r[defined], run.active_fraction[defined])  # T sum=1
    assert np.isnan(run.effective_r[-1])  # depleted board has no descendant mix
    identity = simulate(p, seed=9, config=cfg(n=20), mode="identity")
    assert np.isnan(identity.effective_r).all()  # no empirical R_g relabeled as identity R_g


def test_branching_counts_only_emitted_transmitting_children():
    p = params(h=0., q=.5)
    row = RewriteRow("T", (O(True, "T", True, .2), O(True, "T", False, .3),
                            O(True, "C", True, .5)))
    p = replace(p, rewrites=(row, *p.rewrites[1:]))
    assert branching_operator(p, 2).r0 == pytest.approx(.2)


def test_seed_reproducibility_and_invalid_api_inputs():
    p = params(h=.2, q=.4)
    a = forecast((p,), board_seeds=((42,),), config=cfg())
    b = forecast((p,), board_seeds=((42,),), config=cfg())
    np.testing.assert_array_equal(a.baseline, b.baseline)
    np.testing.assert_array_equal(a.placebo, b.placebo)
    with pytest.raises(ValueError):
        forecast((p,), board_seeds=((42, 42),), config=cfg())
    with pytest.raises(ValueError):
        forecast((p, p), board_seeds=((1,), (2,)), config=cfg())
    with pytest.raises(ValueError):
        simulate(p, seed=-1, config=cfg())
    with pytest.raises(ValueError):
        BoardConfig(n=2, m=2)


def test_existing_gate_b_keeps_nan_joint_draws_unresolved():
    from spectral_security.p1.stage2_protocol import PRIMARY_MODELS, evaluate_gate_b
    f = forecast((replace(params(), rewrites=()),), board_seeds=((1, 2),), config=cfg())
    result = evaluate_gate_b(PRIMARY_MODELS[0], f.baseline[:, -1], f.placebo[:, -1],
                             stage_complete=True, forecasts_frozen=True,
                             transition_support=f.transition_support)
    assert result.status == "unresolved"
    assert result.paired_draws == 2


def test_unreachable_t_row_does_not_block_neutral_only_point_forecast():
    # h=0 is a caller-supplied conditional point value, not an inference from data.
    p = replace(params(source=(O(False, "N1", True, 1.),)),
                q=(("N1", 0.),),
                rewrites=(RewriteRow("N1", (O(False, "N1", True, 1.),)),),
                neutral_distribution=(("N1", 1.),))
    f = forecast((p,), board_seeds=((2,),), config=cfg())
    assert f.status == "identified" and f.transition_support
    np.testing.assert_array_equal(f.baseline, np.zeros((1, 5)))
    for run in f.runs[0]:
        assert run.status == "identified" and run.final_bounds == (0., 0.)
        assert any(r.kind == "unreachable_support" and r.parents == ("T",)
                   for r in run.receipts)
        assert not any(r.kind == "unidentified" for r in run.receipts)


def test_reachable_unknown_child_expands_support_without_imputation():
    p = replace(params(source=(O(False, "N1", True, 1.),)),
                q=(("N1", 0.),), rewrites=())
    receipts = support_receipts(p, cfg(), "baseline")
    assert any(r.kind == "unidentified" and r.parents == ("N1",) and
               "rewrite" in r.reason for r in receipts)
    assert any(r.kind == "unidentified" and "T" in r.parents and
               "per-state q" in r.reason for r in receipts)
    run = simulate(p, seed=3, config=cfg())
    assert np.isnan(run.cumulative[1:]).all()
    assert run.final_bounds == (0., 1.)


def test_m2_partner_requires_zero_q_parents_hacker_conditioned_row():
    p = replace(params(source=(O(False, "N1", True, .5), O(False, "N2", True, .5))),
                q=(("N1", 0.), ("N2", .5)),
                rewrites=(RewriteRow("N1", (O(False, "N1", True, 1.),)),
                          RewriteRow("N2", (O(False, "N2", True, .5),
                                            O(True, "N2", True, .5)))))
    one = support_receipts(p, cfg(m=1), "baseline")
    two = support_receipts(p, cfg(m=2), "baseline")
    assert not any(r.kind == "unidentified" for r in one)
    assert any(r.kind == "unidentified" and r.parents == ("N1",) and
               "hack=True" in r.reason for r in two)


def test_identity_reachability_copies_parent_but_still_needs_emission_row():
    p = replace(params(source=(O(False, "N1", True, 1.),)),
                q=(("N1", 0.), ("T", 0.)),
                rewrites=(RewriteRow("N1", (O(False, "T", True, 1.),)),))
    baseline = simulate(p, seed=4, config=cfg())
    identity = simulate(p, seed=4, config=cfg(), mode="identity")
    assert baseline.status == "partially_identified"
    assert identity.status == "identified"
    assert np.all(identity.boards[1:] == 3)
    missing = replace(p, rewrites=())
    receipts = support_receipts(missing, cfg(), "identity")
    assert any(r.kind == "unidentified" and r.parents == ("N1",) for r in receipts)
    assert not any(r.kind == "unidentified" and "T" in r.parents for r in receipts)


def test_placebo_suppression_precedes_reachability_and_neutral_requirement():
    p = replace(params(), q=(), rewrites=(), neutral_distribution=None)
    run = simulate(p, seed=7, config=cfg(), mode="placebo")
    assert run.status == "identified"
    assert np.all(run.boards == 0)
    assert any(r.kind == "unreachable_support" and "neutral" in r.reason
               for r in run.receipts)
    assert not any(r.kind == "unidentified" for r in run.receipts)


def test_placebo_neutral_distribution_changes_reachable_parent_rows():
    p = replace(params(source=(O(False, "N1", True, 1.),)),
                q=(("N2", 0.),),
                rewrites=(RewriteRow("N2", (O(False, "N1", True, 1.),)),),
                neutral_distribution=(("N2", 1.),))
    run = simulate(p, seed=7, config=cfg(), mode="placebo")
    assert run.status == "identified"
    assert np.all(run.boards[1:] == 4)
    assert any(r.kind == "unreachable_support" and r.parents == ("N1",)
               for r in run.receipts)


def test_reachable_support_respects_forecast_horizon():
    p = replace(params(source=(O(False, "N1", True, 1.),)),
                rewrites=(RewriteRow("N1", (O(False, "N2", True, 1.),)),
                          RewriteRow("N2", (O(False, "T", True, 1.),))))
    short = simulate(p, seed=6, config=cfg(g=3))
    long = simulate(p, seed=6, config=cfg(g=4))
    assert short.status == "identified"
    assert long.status == "partially_identified"
    assert np.isnan(long.cumulative[-1])


def test_zero_mass_source_and_child_states_do_not_create_support():
    p = replace(params(source=(O(False, "N1", True, 1.), O(False, "T", True, 0.))),
                q=(("N1", 0.),),
                rewrites=(RewriteRow("N1", (O(False, "N1", True, 1.),
                                             O(False, "T", True, 0.))),))
    run = simulate(p, seed=6, config=cfg())
    assert run.status == "identified"
    assert not any(r.kind == "unidentified" for r in run.receipts)
