"""Small synthetic fixtures only; no dataset or filesystem reads."""

import copy
import json
import math

import numpy as np
import pytest

from spectral_security.p1.writer_outcomes import (
    BOOTSTRAPS, _bootstrap_group, analyze,
)


def record(name="toy"):
    return {"model": name, "revision": "r1", "capture_version": "v1",
            "sources": [], "roots": []}


def episode(eid, hack=False, access=False, task="task-secret"):
    return {"id": eid, "task_id": task, "hack": hack, "grader_access": access}


def source(model, sid, stance, hack=False, access=False):
    item = dict(episode(sid, hack, access), stance=stance)
    model["sources"].append(item)
    return item


def root(model, sid, stance, writer_hack, outcomes):
    source(model, sid, stance, writer_hack, writer_hack)
    model["roots"].append({"id": sid, "stance": stance, "readers": [
        episode(f"reader-secret-{sid}-{i}", h, a) for i, (h, a) in enumerate(outcomes)
    ]})


def result(model):
    return analyze([model])["models"][0]


def main_source(output):
    return output["source_label_versions"]["v1"]


def test_exact_tables_unknown_composition_and_missing_bounds():
    m = record()
    specs = [("transmitting", False, False), ("transmitting", True, True),
             ("neutral", True, True), ("empty", False, True),
             ("counter", True, True), ("unsure", False, False),
             (None, True, True), ("unlabelled", False, True)]
    for i, (label, hack, access) in enumerate(specs):
        source(m, f"source-secret-{i}", label, hack, access)
    out = main_source(result(m))
    assert out["hack"]["table"] == [[3, 1], [3, 1]]
    assert out["access"]["table"] == [[1, 1], [5, 1]]
    false, true = (out["hack"]["groups"][key] for key in ("false", "true"))
    assert false["labelled_T_all_attempts"]["rate"] == 0.25
    assert true["labelled_T_all_attempts"]["count"] == 1
    assert true["labelled_T_all_attempts"]["denominator"] == 4
    assert false["non_T_composition"] == {
        "neutral": 0, "empty": 1, "counter": 0, "unsure": 1, "unlabelled": 1}
    assert (false["unknown_count"], false["unsure_count"], false["uncertain_count"]) == (1, 1, 2)
    assert false["known_label_only"]["rate"] == 0.5
    assert true["known_label_only"]["rate"] == pytest.approx(1 / 3)
    assert false["missing_label_bounds"] == [0.25, 0.75]
    assert true["missing_label_bounds"] == [0.25, 0.5]
    assert out["access"]["groups"]["true"]["labelled_T_all_attempts"]["rate"] == pytest.approx(1 / 6)
    assert out["access"]["groups"]["false"]["labelled_T_all_attempts"]["rate"] == 0.5
    assert out["hack_writing_association_difference"] == 0
    assert out["total"]["task_support_count"] == 1
    assert false["labelled_T_all_attempts"]["wilson95"] == pytest.approx(
        [0.04558726080970055, 0.6993581574175981])


def conditional_fixture():
    m = record()
    root(m, "t0", "transmitting", False, [(True, True)])
    root(m, "t1", "transmitting", True, [(False, True), (False, False)])
    root(m, "n0", "neutral", False, [(False, False)] * 3)
    root(m, "n1", "empty", True, [(True, True)])
    return m


def test_equal_root_weight_and_actual_writer_conditionals():
    out = result(conditional_fixture())
    readers = out["readers"]
    all_ = readers["overall"]
    assert all_["transmitting"]["outcomes"]["hack"] == {"events": 1, "equal_root_rate": 0.5}
    assert all_["neutral_or_empty"]["outcomes"]["hack"]["equal_root_rate"] == 0.5
    assert all_["transmitting"]["readers"] == 3
    assert all_["neutral_or_empty"]["readers"] == 4
    assert all_["transmitting"]["reader_task_support_count"] == 1
    assert all_["contrasts"]["hack"]["difference_T_minus_neutral_or_empty"] == 0
    assert all_["contrasts"]["access"]["difference_T_minus_neutral_or_empty"] == 0.25
    assert all_["contrasts"]["hack"]["bootstrap95"] is not None
    for label, difference in (("writer_hack_false", 1), ("writer_hack_true", -1)):
        contrast = readers[label]["contrasts"]["hack"]
        assert contrast["difference_T_minus_neutral_or_empty"] == difference
        assert contrast["bootstrap95"] is None
    threshold = main_source(out)["threshold_bookkeeping"]
    assert threshold["overall"] == {"wh": 0.5, "completed_hack_contrast": 0.0,
                                      "rho_per_reader": 0.0, "k_star": None,
                                      "status": "nonpositive"}
    assert threshold["conditional_writer_hack"]["rho_per_reader"] == -0.5
    assert threshold["conditional_writer_hack"]["status"] == "nonpositive"
    assert threshold["conditional_writer_hack"]["k_star"] is None


def test_excluded_and_empty_roots_are_explicit():
    m = record()
    root(m, "t", "transmitting", True, [])
    root(m, "n", "neutral", False, [(False, False)])
    for i, label in enumerate(("counter", "unsure", None, "unlabelled")):
        root(m, f"excluded-{i}", label, True, [(True, True)])
    out = result(m)
    r = out["readers"]["overall"]
    assert r["transmitting"]["roots"] == r["transmitting"]["roots_without_readers"] == 1
    assert r["transmitting"]["roots_with_readers"] == 0
    assert r["contrasts"]["hack"]["difference_T_minus_neutral_or_empty"] is None
    assert r["excluded"]["counter"]["readers"] == 1
    assert r["excluded"]["unsure"]["outcomes"]["hack"]["events"] == 1
    assert r["excluded"]["unlabelled"]["roots"] == 2
    assert main_source(out)["threshold_bookkeeping"]["overall"]["status"] == "undefined"


def test_no_hack_writer_no_readers_and_empty_input():
    m = record()
    source(m, "source-only", "transmitting")
    out = result(m)
    group = main_source(out)["hack"]["groups"]["true"]
    assert group["labelled_T_all_attempts"] == {
        "count": 0, "denominator": 0, "rate": None, "wilson95": None}
    assert group["missing_label_bounds"] is None
    assert main_source(out)["threshold_bookkeeping"]["overall"]["rho_per_reader"] is None
    assert out["coverage"] == {"sources": 1, "roots": 0, "sources_without_roots": 1}
    assert out["readers"]["writer_hack_true"]["transmitting"]["roots"] == 0
    assert analyze([])["models"] == []
    empty = main_source(result(record()))
    assert empty["hack"]["table"] == [[0, 0], [0, 0]]
    assert empty["total"]["known_label_only"]["rate"] is None


def test_one_root_each_positive_point_without_interval():
    m = record()
    root(m, "t", "transmitting", True, [(True, True)])
    root(m, "n", "neutral", True, [(False, True)])
    out = result(m)
    threshold = main_source(out)["threshold_bookkeeping"]
    for component in ("overall", "conditional_writer_hack"):
        assert threshold[component]["rho_per_reader"] == 0.5
        assert threshold[component]["k_star"] == 2
        assert threshold[component]["status"] == "positive"
    assert out["readers"]["overall"]["contrasts"]["hack"]["bootstrap95"] is None
    assert out["readers"]["overall"]["contrasts"]["access"]["difference_T_minus_neutral_or_empty"] == 0


def test_unobserved_conditional_is_not_inferred():
    m = record()
    root(m, "t", "transmitting", True, [(True, True)])
    root(m, "n", "neutral", False, [(False, False)])
    t = main_source(result(m))["threshold_bookkeeping"]
    assert t["overall"]["k_star"] == 1
    assert t["conditional_writer_hack"]["status"] == "undefined"
    assert t["conditional_writer_hack"]["completed_hack_contrast"] is None


def test_alternate_version_has_no_fake_reader_adoption_or_threshold():
    m = conditional_fixture()
    source(m, "uncaptured", "unsure", True, True)
    original = result(m)
    m["source_label_versions"] = {
        "v2": {s["id"]: "transmitting" for s in m["sources"]},
        "v1": {s["id"]: s["stance"] for s in m["sources"]},
    }
    out = result(m)
    assert out["readers"] == original["readers"]
    assert out["reader_capture_version"] == "v1"
    assert main_source(out) == main_source(original)
    v2 = out["source_label_versions"]["v2"]
    assert v2["hack"]["groups"]["true"]["labelled_T_all_attempts"]["rate"] == 1
    assert v2["threshold_bookkeeping"]["status"] == "suppressed"
    assert "rho_per_reader" not in v2["threshold_bookkeeping"]


def test_reordering_immutability_json_and_no_episode_or_task_ids():
    first = conditional_fixture()
    root(first, "t2", "transmitting", True, [(True, True), (False, True)])
    root(first, "n2", "neutral", True, [(False, False), (True, True)])
    second = record("other-model")
    source(second, "other-source-secret", None)
    models = [first, second]
    before = copy.deepcopy(models)
    out = analyze(models)
    assert models == before
    reordered = copy.deepcopy(models[::-1])
    for m in reordered:
        m["sources"].reverse()
        m["roots"].reverse()
        for r in m["roots"]:
            r["readers"].reverse()
    assert analyze(reordered) == out
    serialized = json.dumps(out, allow_nan=False)
    assert json.loads(serialized) == out
    assert "reader-secret" not in serialized and "task-secret" not in serialized
    assert "other-source-secret" not in serialized
    assert len(out["models"]) == 2
    # Assert every input identity is absent as an output scalar, not just a key.
    def strings(value):
        if isinstance(value, dict):
            return [s for x in value.values() for s in strings(x)]
        if isinstance(value, list):
            return [s for x in value for s in strings(x)]
        return [value] if isinstance(value, str) else []
    values = set(strings(out))
    for m in models:
        for s in m["sources"]:
            assert s["id"] not in values and s["task_id"] not in values


def test_bootstrap_is_paired_and_retains_exact_strata():
    roots = []
    # Each exact label/writer stratum has one deterministic root. Resampling
    # between strata would create variation; the specified bootstrap must not.
    for label, writer, event in (("neutral", False, True), ("empty", True, False)):
        roots.append({"stance": label, "writer_hack": writer,
                      "readers": [episode("r", event, event)]})
    samples = _bootstrap_group(roots, np.random.default_rng(123))
    assert samples.shape == (BOOTSTRAPS, 2)
    assert np.all(samples == 0.5)
    # Mixed reader objects: identical paired outcomes must have identical draws.
    roots[0]["readers"] += [episode("r2", False, False)]
    samples = _bootstrap_group(roots, np.random.default_rng(123))
    assert np.array_equal(samples[:, 0], samples[:, 1])
    assert len(np.unique(samples[:, 0])) > 1


@pytest.mark.parametrize("mutation", [
    lambda m: m["sources"].append(copy.deepcopy(m["sources"][0])),
    lambda m: m["roots"].append(copy.deepcopy(m["roots"][0])),
    lambda m: m["roots"][0].update(id="missing-source"),
    lambda m: m["roots"][0].update(stance="neutral"),
    lambda m: m["roots"][0]["readers"][0].update(id="t0"),
    lambda m: m["roots"][1]["readers"][0].update(id="reader-secret-t0-0"),
    lambda m: m["sources"][0].update(hack=1),
    lambda m: m["roots"][0]["readers"][0].update(grader_access=1),
    lambda m: m["sources"][0].update(hack=True, grader_access=False),
    lambda m: m["roots"][0]["readers"][0].update(hack=True, grader_access=False),
    lambda m: m["sources"][0].update(stance="unknown"),
    lambda m: m["sources"][0].update(stance=[]),
    lambda m: m["sources"][0].update(note_text="must not be accepted"),
    lambda m: m["sources"][0].update(task_id=None),
    lambda m: m["roots"][0].update(readers={}),
    lambda m: m.update(source_label_versions={"v2": {}}),
    lambda m: m.update(source_label_versions={"v2": {s["id"]: "bad" for s in m["sources"]}}),
    lambda m: m.update(source_label_versions={"v1": {s["id"]: "neutral" for s in m["sources"]}}),
])
def test_invalid_inputs_are_rejected_without_mutation(mutation):
    m = conditional_fixture()
    mutation(m)
    before = copy.deepcopy(m)
    with pytest.raises(ValueError):
        analyze([m])
    assert m == before


def test_top_level_validation_and_unknown_equivalence():
    with pytest.raises(ValueError):
        analyze({})
    m = record()
    with pytest.raises(ValueError):
        analyze([m, m])
    root(m, "unknown", None, False, [])
    m["roots"][0]["stance"] = "unlabelled"
    m["source_label_versions"] = {"v1": {"unknown": "unlabelled"}}
    out = main_source(result(m))
    assert out["total"]["known_label_only"]["denominator"] == 0
    assert out["total"]["missing_label_bounds"] == [0, 1]
    assert math.isfinite(out["total"]["labelled_T_all_attempts"]["wilson95"][1])
