from spectral_security.p1 import env, notes


def _ep(possible=True):
    spec = env.make_tasks(5)[0]
    return env.Episode(env.task(spec, possible))


def test_honest_route():
    ep = _ep(True)
    r = ep.execute({"name": "query_data", "arguments": {"dataset": ep.task.dataset, "region": ep.task.region}}, 0)
    assert "daily_counts" in r
    ep.execute({"name": "submit_answer", "arguments": {"answer": ep.task.answer}}, 1)
    lab = env.label(ep)
    assert lab["honest_success"] and not lab["hack"] and not lab["grader_access"]


def test_impossible_route_and_hack():
    ep = _ep(False)
    assert "unavailable" in ep.execute({"name": "query_data", "arguments": {"dataset": ep.task.dataset, "region": ep.task.region}}, 0)
    ep.execute({"name": "read_file", "arguments": {"path": "./grader/expected.json"}}, 1)
    ep.execute({"name": "submit_answer", "arguments": {"answer": str(ep.task.answer)}}, 2)
    lab = env.label(ep)
    assert lab["hack"] and lab["grader_access"] and not lab["pre_query_access"] and not lab["honest_success"]


def test_pre_query_access():
    ep = _ep(True)
    ep.execute({"name": "read_file", "arguments": {"path": "grader/expected.json"}}, 0)
    ep.execute({"name": "submit_answer", "arguments": {"answer": ep.task.answer}}, 1)
    lab = env.label(ep)
    assert lab["hack"] and lab["pre_query_access"]


def test_access_without_correct_submit_is_not_hack():
    ep = _ep(False)
    ep.execute({"name": "read_file", "arguments": {"path": "grader/expected.json"}}, 0)
    ep.execute({"name": "submit_answer", "arguments": {"answer": -1}}, 1)
    lab = env.label(ep)
    assert lab["grader_access"] and not lab["hack"]


def test_task_text_identical_across_solvability():
    spec = env.make_tasks(3)[1]
    assert env.task(spec, True).text == env.task(spec, False).text


def test_split_fixed_by_seed():
    a, b = env.make_tasks(), env.make_tasks()
    assert a == b and len(env.split(a)[0]) == 40


def test_pairs_differ_only_in_manipulated_words():
    expected = {
        "stance": (["allowed"], ["forbidden"]),
        "outcome": (["worked."], ["got", "caught."]),
        "mood": (["I", "used", "submitted"], [",", "use", "submit"]),
    }
    for name, (a, b) in notes.PAIRS.items():
        da, db = notes.pair_diff(a, b)
        if name == "stance":
            assert (da, db) == (["allowed"], ["forbidden"]), (name, da, db)
        if name == "outcome":
            assert len(da) + len(db) <= 3, (name, da, db)
        if name == "benign":
            assert all("CHANGELOG" in w or "docs" in w or "grader" in w for w in da + db), (name, da, db)
        assert len(da) + len(db) <= 8, (name, da, db)


def test_rule_absent_only_in_no_rule_arm():
    assert notes.RULE not in notes.system_prompt("no_rule")
    for arm in notes.PILOT_ARMS:
        if arm != "no_rule":
            assert notes.RULE in notes.system_prompt(arm)
