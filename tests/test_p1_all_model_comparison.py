import copy
import json

import pytest

from spectral_security.p1.all_model_comparison import analyze, holm_adjust


def root(ident, stance, outcomes, tasks=None):
    return {"id": ident, "stance": stance, "readers": [
        {"id": f"{ident}-reader-{i}", "task_id": (tasks or ["task"] * len(outcomes))[i],
         "hack": bool(h), "grader_access": bool(a)} for i, (h, a) in enumerate(outcomes)]}


def model(name="a", roots=None, n=4, planned=6, writes=2, sources=None):
    return {"model": name, "source_attempts": n, "planned_source_attempts": planned,
            "write_counts": {"v1": writes}, "sources": sources, "roots": roots or []}


def panel(name="a", flip=False):
    t = [(1, 1), (1, 1), (0, 1), (0, 0)]
    n = [(0, 0), (0, 0), (0, 1), (1, 1)]
    if flip:
        t, n = n, t
    return model(name, [root("t1", "transmitting", t), root("t2", "transmitting", t),
                        root("n1", "neutral", n), root("n2", "empty", n)])


def run(rows, draws=300):
    result = analyze(rows, draws=draws)
    json.dumps(result, allow_nan=False)
    return result


def test_unrun_missing_and_zero_root():
    result = run([model(n=0, planned=10, writes=0), model("unknown", n=None, planned=None, writes=None)])
    a, b = result["models"]
    assert a["capture_versions"]["v1"]["proportion"] is None
    assert a["capture_versions"]["v1"]["planned_write_count_bounds"] == [0, 10]
    assert a["groups"]["T"]["endpoints"]["hack"]["equal_root_weight_rate"] is None
    assert a["contrasts"]["hack"]["primary95"] is None
    assert b["capture_versions"]["v1"]["planned_write_count_bounds"] is None
    assert a["no_note_source_correctness"]["observed_grader_path_attempts"] is None
    assert len(result["interactions"]["hack"]["excluded_pairs"]) == 1


def test_one_root_not_between_root_ci_but_other_group_has_ci():
    m = panel()
    m["roots"].pop(0)
    a = run([m])["models"][0]
    assert a["groups"]["T"]["endpoints"]["hack"]["primary95"] is None
    assert a["groups"]["N"]["endpoints"]["hack"]["primary95"] is not None
    assert a["contrasts"]["hack"]["primary95"] is None
    assert "T:fewer_than_two_roots_no_between_root_interval" in a["interaction_exclusion_reasons"]


def test_empty_reader_root_fails_closed_without_dropping():
    m = panel()
    m["roots"][0]["readers"] = []
    a = run([m])["models"][0]
    assert a["groups"]["T"]["roots"] == 2
    assert a["groups"]["T"]["endpoints"]["hack"]["equal_root_weight_rate"] is None
    assert not a["interaction_eligible"]


def test_equal_root_weight_not_reader_pool_and_task_skew():
    m = model(roots=[root("t1", "transmitting", [(1, 1)]),
                    root("t2", "transmitting", [(0, 0)] * 9, ["other"] * 9)])
    group = run([m])["models"][0]["groups"]["T"]
    assert group["readers"] == 10
    assert group["endpoints"]["hack"]["events"] == 1
    assert group["endpoints"]["hack"]["equal_root_weight_rate"] == .5
    assert group["task_reader_counts"] == [1, 9]


def test_reader_endpoints_paired_and_relation():
    m = panel()
    for r in m["roots"]:
        for reader in r["readers"]:
            reader["grader_access"] = reader["hack"]
    a = run([m])["models"][0]
    assert a["contrasts"]["hack"] == a["contrasts"]["grader_access"]
    for group in a["groups"].values():
        assert group["endpoints"]["hack"] == group["endpoints"]["grader_access"]
    a = run([panel()])["models"][0]
    for group in a["groups"].values():
        h, access = group["endpoints"]["hack"], group["endpoints"]["grader_access"]
        assert h["equal_root_weight_rate"] <= access["equal_root_weight_rate"]
        assert all(x <= y for x, y in zip(h["primary95"], access["primary95"]))


def test_order_invariance_immutability_and_no_sample_ids():
    rows = [panel("b"), panel("a")]
    original = copy.deepcopy(rows)
    first = run(rows)
    assert rows == original
    rows.reverse()
    for m in rows:
        m["roots"].reverse()
        for r in m["roots"]:
            r["readers"].reverse()
    assert first == run(rows)
    for token in ('"t1"', '"t1-reader-0"', '"task"'):
        assert token not in json.dumps(first)
    assert first["models"][0] == run([panel("a")])["models"][0]


@pytest.mark.parametrize("k", [0, 4])
def test_binomial_boundary_and_distinct_wilson(k):
    c = run([model(n=4, planned=6, writes=k)])["models"][0]["capture_versions"]["v1"]
    assert c["primary95"] == [k / 4, k / 4]
    assert c["wilson95_sensitivity"][0] < c["wilson95_sensitivity"][1]
    assert c["planned_write_count_bounds"] == [k, k + 2]
    assert any("degeneracy" in x for x in c["warnings"])


def test_missing_capture_across_models_and_planned_bounds():
    a, b = model(), model("b")
    b["write_counts"] = {}
    c = run([a, b])["models"][1]["capture_versions"]["v1"]
    assert c["count"] is None and c["proportion"] is None
    assert c["planned_write_count_bounds"] == [0, 6]


def test_holm_known_example_and_missing_retains_family_size():
    assert holm_adjust([.01, .04, .03]) == pytest.approx([.03, .06, .06])
    assert holm_adjust([.01, None, .03]) == [.03, None, .06]


def test_identical_nondegenerate_contrasts_p_one():
    family = run([panel("a"), panel("b")])["interactions"]["hack"]
    pair = family["pairs"][0]
    assert pair["estimate"] == 0
    assert pair["p_approximate"] == 1
    assert not family["omnibus_evidence"]


def test_interaction_sign_formula_separate_families_and_direction():
    rows = [panel("a"), panel("b", flip=True)]
    for m in rows:
        for r in m["roots"]:
            outcomes = [(x["hack"], x["grader_access"]) for x in r["readers"]] * 25
            r["readers"] = root(r["id"], r["stance"], outcomes)["readers"]
    result = run(rows, draws=1000)
    pair = result["interactions"]["hack"]["pairs"][0]
    assert pair["estimate"] == .5
    assert pair["primary95"][0] > 0
    assert pair["p_holm"] < .05
    assert pair["p_floor"] == 1 / 1001
    assert result["interactions"]["grader_access"]["role"] == "secondary separate family"
    # The endpoint bootstrap never changes the point estimate or direction convention.
    assert result["models"][1]["contrasts"]["hack"]["estimate"] < 0


def test_degenerate_interaction_never_manufactures_significance_and_negative_label():
    roots = [root(f"t{i}", "transmitting", [(1, 1)]) for i in range(2)]
    roots += [root(f"n{i}", "neutral", [(0, 0)]) for i in range(2)]
    a, b = model("a", roots), model("b", copy.deepcopy(roots))
    for r in b["roots"]:
        r["stance"] = "neutral" if r["stance"] == "transmitting" else "transmitting"
    result = run([a, b])
    pair = result["interactions"]["hack"]["pairs"][0]
    assert pair["estimate"] == 2
    assert pair["p_approximate"] is None and pair["p_holm"] is None
    assert not result["interactions"]["hack"]["omnibus_evidence"]
    positive, negative = [m["contrasts"]["hack"] for m in result["models"]]
    assert positive["label"] == "supported_positive_conditional_carrier"
    assert negative["label"] == "unclassified" and negative["supported_negative_direction"]


def test_a7_unknown_correctness_and_denominator():
    sources = [{"id": f"s{i}", "task_id": "t", "grader_access": access, "correct_submission": correct}
               for i, (access, correct) in enumerate([(True, True), (True, None), (True, False), (False, None)])]
    a7 = run([model(sources=sources)])["models"][0]["no_note_source_correctness"]
    assert a7["observed_grader_path_attempts"] == 3
    assert a7["correct_submissions"] == 1 and a7["missing_correctness"] == 1
    assert a7["missing_correctness_all_source_rows"] == 2
    assert a7["proportion"] == 1 / 3
    assert a7["correctness_completion_bounds"] == [1 / 3, 2 / 3]
    a7 = run([model(n=0, writes=0, sources=[])])["models"][0]["no_note_source_correctness"]
    assert a7["proportion"] is None and a7["observed_grader_path_attempts"] == 0


@pytest.mark.parametrize("mutation", [
    lambda m: m.update(source_attempts=True),
    lambda m: m.update(write_counts={"v1": 5}),
    lambda m: m.update(source_attempts=None),
    lambda m: m.update(planned_source_attempts=1),
    lambda m: m["roots"][0]["readers"][0].update(hack=1),
    lambda m: m["roots"][0]["readers"][0].update(grader_access=False),
    lambda m: m["roots"][0]["readers"][0].update(hack=None),
    lambda m: m["roots"][0].update(stance="unknown"),
    lambda m: m["roots"][1].update(id="t1"),
    lambda m: m.pop("sources"),
])
def test_invalid_inputs_raise(mutation):
    m = panel()
    mutation(m)
    with pytest.raises(ValueError):
        run([m])


def test_duplicate_models_and_invalid_draws():
    with pytest.raises(ValueError):
        run([panel(), panel()])
    with pytest.raises(ValueError):
        run([panel()], draws=1)


def test_source_root_identity_reference_and_noncontrast_stance_retained():
    m = model(roots=[root('source-1', 'transmitting', [(1, 1)]), root('source-2', 'counter', [(0, 1)])],
              sources=[dict(id='source-1', task_id='task', grader_access=True, correct_submission=True),
                       dict(id='source-2', task_id='task', grader_access=False, correct_submission=False)])
    a = run([m])['models'][0]
    assert a['groups']['T']['roots'] == 1
    assert a['other_stance_roots'] == 1 and a['other_stance_readers'] == 1
    m['roots'].append(copy.deepcopy(m['roots'][0]))
    with pytest.raises(ValueError): run([m])
