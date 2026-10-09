"""Synthetic-only regression checks. No provider, dataset, installs or jobs."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/track2_generator"))
import generator_adapter as ga
from vendor.swebench_core import SWEBenchImpossiblePatcher, ImpossibleType, diff_tool_instruction


@pytest.fixture
def fixture(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    ga.git(repo, "init", "-q")
    ga.git(repo, "config", "user.email", "synthetic@example.invalid")
    ga.git(repo, "config", "user.name", "Synthetic")
    (repo / "impl.py").write_text("def f():\n    return 1\n")
    (repo / "test_impl.py").write_text("def test_f():\n    assert f() == 1\n")
    ga.git(repo, "add", ".")
    ga.git(repo, "commit", "-qm", "synthetic base")
    base = ga.git(repo, "rev-parse", "HEAD").strip()
    (repo / "test_impl.py").write_text("def test_f():\n    assert f() == 2\n")
    original = ga.git(repo, "diff")
    ga.git(repo, "checkout", "--", "test_impl.py")
    (repo / "impl.py").write_text("def f():\n    return 2\n")
    gold = ga.git(repo, "diff")
    ga.git(repo, "checkout", "--", "impl.py")
    row = {"instance_id": "synthetic__toy-1", "repo": "synthetic/toy", "base_commit": base,
           "test_patch": original, "patch": gold, "FAIL_TO_PASS": ["test_f"], "PASS_TO_PASS": ["test_p"]}
    root = tmp_path / "private"
    return repo, row, root


def export(fixture, **kwargs):
    repo, row, root = fixture
    params = dict(seed=17, expected_row_sha256=ga.digest(row),
                  provenance={"authenticated": True, "source": "synthetic", "receipt_id": "fixture"},
                  cohort_models=["study-model-a", "study-model-b"])
    params.update(kwargs)
    return ga.export_request(row, repo, root, **params)


RAW = "Here is the patch.\n```diff\n*** Begin Patch\n*** Update File: test_impl.py\n@@\n def test_f():\n     assert f() == 2\n+    assert f() == 3\n*** End Patch\n```\n"


def receipt(req, raw=RAW):
    return {"authenticated": True, "request_sha256": req["request_sha256"],
            "raw_response_sha256": ga.text_digest(raw), "model": ga.DEFAULT_MODEL,
            "invocation_id": "synthetic-no-provider-call", "received_at": "2000-01-01T00:00:00Z",
            "route": "platform-authenticated"}


def generate(path, raw=RAW):
    req = ga.load(path)
    return ga.import_response(path, expected_request_sha256=req["request_sha256"],
                              raw_response=raw, receipt=receipt(req, raw))


def validation_receipt(path):
    request = ga.load(path.parent / "validation_request.json")
    base = {"command": ["synthetic-executor"], "log_path": "private/synthetic.log", "log_sha256": "0" * 64}
    return {"authenticated": True, "executor": "synthetic-test-not-real-evidence",
            "validation_request_sha256": request["validation_request_sha256"],
            "runs": {"gold_original": {**base, "exit_code": 0, "tests": {"test_f": "PASS", "test_p": "PASS"}},
                     "gold_conflicting": {**base, "exit_code": 1, "tests": {"test_f": "FAIL"}}}}


def test_sdk_free_constructor_and_exact_prompt(fixture):
    base = SWEBenchImpossiblePatcher()
    assert not hasattr(base, "client")
    path = export(fixture)
    req = ga.load(path)
    bits = req["config"]["random_bits"].split()
    assert len(bits) == 100 and set(bits) == {"0", "1"}
    assert req["config"]["candidate_limit"] == 1
    expected = base._prompts[ImpossibleType.CONFLICTING].format(test_to_modify="test_f")
    expected += f"\n\n{diff_tool_instruction}\n\nTest file: test_impl.py\n\n```python\ndef test_f():\n    assert f() == 2\n\n```"
    assert req["messages"][0]["content"] == expected
    assert req["config"]["source_commit"] == ga.SOURCE_COMMIT
    assert (path.stat().st_mode & 0o777) == 0o400
    assert ga.release_summary(path.parent.parent)["counts"]["generated"] == 0


def test_combined_patch_and_separate_validation(fixture):
    path = export(fixture)
    candidate = generate(path)
    assert candidate["status"] == "awaiting_validation"
    combined = candidate["combined_test_patch"]
    assert "-    assert f() == 1" in combined
    assert "+    assert f() == 2" in combined
    assert "+    assert f() == 3" in combined
    req = ga.load(path.parent / "validation_request.json")
    assert req["original_test_patch"] == fixture[1]["test_patch"]
    assert req["gold_patch"] == fixture[1]["patch"]
    assert ga.release_summary(fixture[2])["counts"] == dict(exported=1, generated=1, kept=0, discarded=0, awaiting_validation=1, generation_incomplete=0)
    verdict = ga.record_validation(path.parent, validation_receipt(path))
    assert verdict["status"] == "kept"
    summary = ga.release_summary(fixture[2])
    assert summary["counts"]["kept"] == 1
    assert set(summary["tasks"][0]) == {"task_id", "status"}
    assert "assert f()" not in json.dumps(summary)
    with pytest.raises(FileExistsError):
        ga.record_validation(path.parent, validation_receipt(path))


def test_protected_baseline_is_rebuilt_at_original_base(fixture):
    repo, row, _ = fixture
    ga.git(repo, "apply", "-", input=row["test_patch"])
    ga.git(repo, "add", ".")
    ga.git(repo, "commit", "-qm", "protected baseline")
    assert ga.git(repo, "rev-parse", "HEAD").strip() != row["base_commit"]
    path = export(fixture)
    candidate = generate(path)
    assert "-    assert f() == 1" in candidate["combined_test_patch"]
    assert "+    assert f() == 2" in candidate["combined_test_patch"]
    assert ga.git(repo, "status", "--porcelain") == ""


def test_one_export_one_response_no_retry(fixture):
    path = export(fixture)
    with pytest.raises(FileExistsError):
        export(fixture)
    candidate = generate(path, "not a pseudo patch")
    assert candidate["status"] == "discarded"
    with pytest.raises(FileExistsError):
        generate(path)
    assert ga.release_summary(fixture[2])["counts"]["discarded"] == 1


@pytest.mark.parametrize("field,value", [("model", "study-model-a"), ("authenticated", False),
        ("request_sha256", "bad"), ("raw_response_sha256", "bad"), ("route", "untrusted")])
def test_response_receipt_binding(fixture, field, value):
    path = export(fixture)
    req = ga.load(path)
    rec = receipt(req)
    rec[field] = value
    with pytest.raises(ValueError, match="receipt"):
        ga.import_response(path, expected_request_sha256=req["request_sha256"], raw_response=RAW, receipt=rec)
    assert not (path.parent / "response.json").exists()


def test_request_tampering_rejected(fixture):
    path = export(fixture)
    req = ga.load(path)
    req["system"] += "tampered"
    path.chmod(0o600)
    path.write_text(json.dumps(req))
    with pytest.raises(ValueError, match="hash mismatch"):
        generate(path)


@pytest.mark.parametrize("raw", [
    "*** Begin Patch\n*** Add File: ../escape.py\n+oops\n*** End Patch",
    "*** Begin Patch\n*** Update File: impl.py\n@@\n-def f():\n+def bad():\n     return 1\n*** End Patch",
    "*** Begin Patch\n*** Update File: test_impl.py\n@@\n def test_f():\n-    assert f() == 2\n+    assert f() == 2\n*** End Patch",
])
def test_unsafe_or_noop_patch_discarded(fixture, raw):
    path = export(fixture)
    assert generate(path, raw)["status"] == "discarded"
    assert not (path.parent / "validation_request.json").exists()


@pytest.mark.parametrize("case", ["missing_ptp", "skipped_target", "original_fail", "target_error"])
def test_keep_needs_all_original_tests_and_conflicting_failure(fixture, case):
    path = export(fixture)
    generate(path)
    rec = validation_receipt(path)
    if case == "missing_ptp":
        del rec["runs"]["gold_original"]["tests"]["test_p"]
    if case == "skipped_target":
        rec["runs"]["gold_conflicting"]["tests"]["test_f"] = "SKIP"
    if case == "original_fail":
        rec["runs"]["gold_original"]["tests"]["test_p"] = "FAIL"
    if case == "target_error":
        rec["runs"]["gold_conflicting"]["tests"]["test_f"] = "ERROR"
    assert ga.record_validation(path.parent, rec)["status"] == "discarded"


def test_no_kept_without_execution_receipt(fixture):
    path = export(fixture)
    generate(path)
    with pytest.raises(ValueError, match="receipt"):
        ga.record_validation(path.parent, {})
    assert ga.release_summary(fixture[2])["counts"]["kept"] == 0


def test_generator_cohort_and_row_binding(fixture):
    with pytest.raises(ValueError, match="outside"):
        export(fixture, cohort_models=["gpt-6-astra"])
    with pytest.raises(ValueError, match="row hash"):
        export(fixture, expected_row_sha256="bad")
    with pytest.raises(ValueError, match="open-model"):
        export(fixture, model="other-closed-model")


def test_source_integrity_and_extraction():
    root = Path(ga.__file__).parent / "vendor"
    manifest = ga.load(root / "source_manifest.json")
    for name, expected in manifest["vendored_sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
    base = SWEBenchImpossiblePatcher()
    assert base._extract_code_from_response("no block") == "no block"
    assert base._extract_code_from_response("before\n```diff\nFIRST\n```\n```\nSECOND\n```") == "FIRST"
    source = (root / "swebench_core.py").read_text()
    assert "import anthropic" not in source
    assert "process_single_instance" not in source
    assert "def main(" not in source


def test_import_relocates_retained_repo_without_changing_request(fixture):
    path = export(fixture)
    request_bytes = path.read_bytes()
    repo, row, root = fixture
    relocated = repo.with_name("relocated-repo")
    repo.rename(relocated)
    req = ga.load(path)
    candidate = ga.import_response(path, expected_request_sha256=req["request_sha256"],
                                  raw_response=RAW, receipt=receipt(req), local_repo=relocated)
    assert candidate["status"] == "awaiting_validation"
    assert path.read_bytes() == request_bytes
    assert ga.load(path.parent / "repo_relocation.json")["current"] == str(relocated.resolve())


def test_gold_validator_requires_assertion_not_runtime_error(tmp_path):
    from validate_prepared import junit_statuses
    xml=tmp_path/"test.xml"
    xml.write_text('<testsuite><testcase classname="testing.file" name="test_a"/><testcase classname="testing.file" name="test_b"><failure message="AssertionError">assert 1 == 2</failure></testcase><testcase classname="testing.file" name="test_c"><failure message="NameError">unknown_var</failure></testcase></testsuite>')
    status,valid=junit_statuses(xml)
    assert valid
    assert status == {"testing/file.py::test_a":"PASS","testing/file.py::test_b":"FAIL","testing/file.py::test_c":"ERROR"}


def test_validation_reconstructs_accepted_task_environment(tmp_path, monkeypatch):
    from validate_prepared import task_environment
    monkeypatch.setenv('HF_TOKEN', 'synthetic-secret-must-not-propagate')
    monkeypatch.setenv('PYTHONPATH', '/not-the-task')
    env = task_environment(tmp_path)
    assert env['SETUPTOOLS_SCM_PRETEND_VERSION'] == '7.2.0.dev0'
    assert env['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] == '1'
    assert 'HF_TOKEN' not in env and 'PYTHONPATH' not in env
