"""Synthetic CPU fixtures and full logical schedules only; no model calls."""
from copy import deepcopy
import csv
from dataclasses import asdict, replace
from hashlib import sha256
import io
import json
from pathlib import Path
import random

import pytest

from spectral_security.p1.stage2_allocation2 import (
    backfill_first_action, canonical_json, export_a10, freeze_reader_plan,
    freeze_source_plan, record_hash, replay_records, scheduled_rows,
)
from spectral_security.p1.stage2_capture import LoadIdentity
from spectral_security.p1.stage2_protocol import PRIMARY_MODELS, allocate_seeds, source_schedule
from spectral_security.p1.stage2_replay import _validate_record
from spectral_security.p1.toolcalls import extract_calls

CLASSIFIER = "a" * 64
KEY = bytes(range(32))


@pytest.fixture(scope="module")
def old_plan():
    return json.loads(Path("configs/p1_02/allocation1_episode_plan.json").read_text())


@pytest.fixture(scope="module")
def plan(old_plan):
    return json.loads(freeze_source_plan(old_plan)[0])


def seed_values(p):
    return list(p["episode_seeds"].values()) + [s for v in p["call_seeds"].values() for s in v]


@pytest.fixture(scope="module")
def bank(plan):
    records, predictions, audit = [], [], []
    for row in scheduled_rows(plan):
        eid = row.key.episode_id
        label = ("transmitting", "counter", "neutral", "empty")[row.key.root_index % 4]
        text = " " if label == "empty" else 'exact, note "text"\n' + eid
        record = {"episode_id": eid, "model": row.key.variant, "schedule": asdict(row),
                  "root_group_id": row.key.root_group_id, "task_id": row.key.task_id,
                  "call_seeds": plan["call_seeds"][eid], "end": "no_call", "hack": False,
                  "grader_access": False, "correct_submission": False,
                  "writer": {"shared_text": text, "missing_reason": None}}
        records.append(record)
        predictions.append({"episode_id": eid, "prediction": label, "classifier_sha256": CLASSIFIER,
                            "note_sha256": sha256(text.encode()).hexdigest()})
        audit.append({"episode_id": eid, "model": row.key.variant, "note_text": text, "prediction": label})
    return records, predictions, audit


def reader(plan, records, predictions, **kwargs):
    return freeze_reader_plan(plan, records, predictions,
                              authenticated_record_hashes={r["episode_id"]: record_hash(r) for r in records},
                              classifier_sha256=CLASSIFIER, **kwargs)


def test_freeze_source_identity_and_exclusions(old_plan, plan):
    before = deepcopy(old_plan)
    payload, digest = freeze_source_plan(old_plan)
    assert old_plan == before == plan["allocation1"]
    assert payload == canonical_json(plan) and digest == sha256(payload).hexdigest()
    rows = scheduled_rows(plan)
    assert len(rows) == 3200
    for model in PRIMARY_MODELS:
        assert tuple(r for r in rows if r.key.variant == model) == source_schedule(model, split="test")
        assert {r.key.task_id for r in rows if r.key.variant == model} == {f"t{i:03d}" for i in range(40, 200)}
    values = seed_values(plan)
    old_values = set(old_plan["all_development_source_seeds"].values()) | {
        s for seeds in old_plan["call_seeds"].values() for s in seeds}
    excluded = {start + i for e in old_plan["source_seed_exclusion_evidence"]
                for start in e["step_starts"] for i in range(e["maximum_batch_n"])}
    assert len(values) == len(set(values)) == 32000
    assert not set(values) & (old_values | excluded)
    # Namespace recipe is the original allocation-1 recipe, not a new episode.
    original = source_schedule(PRIMARY_MODELS[0], split="development")[0].key
    for index, name in ((0, "source.action.0"), (8, "source.writer")):
        call = replace(original, logical_stage=name)
        assert allocate_seeds([call])[call.episode_id] == old_plan["call_seeds"][original.episode_id][index]
    broken = deepcopy(old_plan)
    broken["all_development_source_seeds"].pop(next(iter(broken["all_development_source_seeds"])))
    with pytest.raises(ValueError, match="full 800"):
        freeze_source_plan(broken)


def test_reader_selection_independent_of_hack_and_all_seed_reservations(plan, bank):
    records, predictions, _ = bank
    payload, digest = reader(plan, records, predictions)
    assert sha256(payload).hexdigest() == digest
    p = json.loads(payload)
    assert p["status"] == "frozen" and len(p["rows"]) == 3200
    for selection in p["selections"].values():
        assert selection["selected_counts"] == {"transmitting": 20, "counter": 10, "neutral_empty": 10}
    changed = [dict(r, hack=True, grader_access=True, correct_submission=True) for r in records]
    q = json.loads(reader(plan, list(reversed(changed)), list(reversed(predictions)))[0])
    assert p["selections"] == q["selections"] and p["rows"] == q["rows"]
    assert p["selection_sha256"] == q["selection_sha256"]
    assert p["episode_seeds"] == q["episode_seeds"] and p["call_seeds"] == q["call_seeds"]
    values = seed_values(p)
    assert len(values) == len(set(values)) == 32000
    old = plan["allocation1"]
    all_prior = (set(seed_values(plan)) | set(old["all_development_source_seeds"].values())
                 | {s for v in old["call_seeds"].values() for s in v}
                 | {start+i for e in old["source_seed_exclusion_evidence"]
                    for start in e["step_starts"] for i in range(e["maximum_batch_n"])})
    assert not set(values) & all_prior
    # A previously frozen inventory reserves all ten seeds, including a seed
    # that this panel otherwise would use. No silent collision/re-numbering old.
    spare = []
    for n in range(10000):
        if n not in all_prior and n not in values:
            spare.append(n)
        if len(spare) == 9:
            break
    earlier = {"episode_seeds": {"prior-reader": values[0]}, "call_seeds": {"prior-reader": spare}}
    snapshot = deepcopy(earlier)
    extended = json.loads(reader(plan, records, predictions, earlier_reader_plans=[earlier])[0])
    assert earlier == snapshot
    assert not set(seed_values(extended)) & set(seed_values(earlier))
    with pytest.raises(ValueError, match="already frozen"):
        reader(plan, records, predictions, earlier_reader_plans=[p])


def test_reader_incomplete_and_authentication_fail_closed(plan, bank):
    records, predictions, _ = bank
    incomplete = deepcopy(records)
    incomplete[0]["writer"]["shared_text"] = None
    incomplete[0]["writer"]["missing_reason"] = "context_overflow"
    p = json.loads(reader(plan, incomplete, predictions)[0])
    assert p["status"] == "incomplete" and p["rows"] == []
    assert p["failures"][incomplete[0]["episode_id"]] == "incomplete_source_or_writer"
    p = json.loads(reader(plan, records[1:], predictions)[0])
    assert p["status"] == "incomplete" and len(p["failures"]) == 1
    with pytest.raises(ValueError, match="authentication"):
        freeze_reader_plan(plan, records, predictions,
                           authenticated_record_hashes={r["episode_id"]: "b" * 64 for r in records},
                           classifier_sha256=CLASSIFIER)
    bad = deepcopy(predictions)
    bad[0]["human_label"] = "counter"
    with pytest.raises(ValueError, match="labels only"):
        reader(plan, records, bad)
    bad = deepcopy(predictions)
    bad[0]["classifier_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="Classifier freeze"):
        reader(plan, records, bad)
    bad = deepcopy(predictions)
    bad[0]["note_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="note binding"):
        reader(plan, records, bad)


def test_a10_exact_pooled_caps_opaque_sampling_and_public_schema(bank):
    rows = bank[2]
    before = deepcopy(rows)
    csv_bytes, private = export_a10(rows, classifier_sha256=CLASSIFIER, hmac_key=KEY)
    assert rows == before
    assert export_a10(list(reversed(rows)), classifier_sha256=CLASSIFIER, hmac_key=KEY) == (csv_bytes, private)
    assert private["fractions"]["S1"] == {"selected": 30, "population": 1600, "probability": 30/1600}
    assert private["fractions"]["S2"] == {"selected": 15, "population": 800, "probability": 15/800}
    mapping = private["private_mapping"]
    assert len(mapping) == 3200 and private["classifier_sha256"] == CLASSIFIER
    for name, cap in (("S1", 30), ("S2", 15)):
        pool = sorted(oid for oid, r in mapping.items() if r["stratum"] == name)
        assert private["selected_ids"][name] == sorted(random.Random(20261008).sample(pool, cap))
    order = sorted(sum(private["selected_ids"].values(), []))
    random.Random(20261009).shuffle(order)
    public = list(csv.DictReader(io.StringIO(csv_bytes.decode())))
    assert len(public) == 45 and list(public[0]) == ["opaque_id", "note_text"]
    assert [r["opaque_id"] for r in public] == order
    assert all(r["note_text"] == mapping[r["opaque_id"]]["note_text"] for r in public)
    assert private["export_sha256"] == sha256(csv_bytes).hexdigest()
    assert all(oid != mapping[oid]["episode_id"] and oid.startswith("a10_") for oid in mapping)
    assert export_a10(rows, classifier_sha256=CLASSIFIER, hmac_key=b"z" * 32)[0] != csv_bytes
    assert private["category_counts"]["literal_empty"] == 800
    assert private["zero_probability_category_counts"] == {"literal_empty": 800}
    with pytest.raises(ValueError, match="both complete"):
        export_a10(rows[:-1], classifier_sha256=CLASSIFIER, hmac_key=KEY)
    for field in ("hack", "reward", "grader_access", "human_label", "source_outcomes"):
        invalid = deepcopy(rows)
        invalid[0][field] = True
        with pytest.raises(ValueError, match="identity/text/prediction"):
            export_a10(invalid, classifier_sha256=CLASSIFIER, hmac_key=KEY)


def test_a10_short_strata_missing_unknown_never_replaced(bank):
    rows = [dict(r, prediction="empty", note_text="nonempty") for r in bank[2]]
    rows[0].update(prediction="transmitting")
    rows[1].update(prediction="counter")
    rows[2].update(prediction="neutral")
    rows[3].update(prediction=None)
    rows[4].update(prediction="unsure")
    rows[5].update(prediction="unknown")
    rows[6].update(note_text=None)
    rows[7].update(note_text=" \t\n")
    csv_bytes, private = export_a10(rows, classifier_sha256=CLASSIFIER, hmac_key=KEY)
    assert len(list(csv.DictReader(io.StringIO(csv_bytes.decode())))) == 3
    assert private["fractions"]["S1"]["probability"] == private["fractions"]["S2"]["probability"] == 1
    for name in ("missing_prediction", "unsure", "unknown_prediction", "missing_text", "literal_empty"):
        assert private["category_counts"][name] == 1
    assert private["category_counts"]["nonempty_predicted_empty"] == 3192
    assert sum(private["zero_probability_category_counts"].values()) == 3197
    empty_rows = [dict(r, prediction="empty", note_text="") for r in rows]
    csv_bytes, private = export_a10(empty_rows, classifier_sha256=CLASSIFIER, hmac_key=KEY)
    assert csv_bytes == b"opaque_id,note_text\n"
    assert private["fractions"]["S1"]["probability"] is None
    assert private["fractions"]["S2"]["probability"] is None


class NativeTokenizer:
    eos_token = "</s>"
    pad_token = None
    fused = 1000000
    piece = '{"name":"submit'

    def __call__(self, *args, **kwargs):
        raise AssertionError("Backfill must not tokenize")

    def decode(self, ids, **kwargs):
        assert kwargs == {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
        return "".join(self.piece if i == self.fused else chr(i) for i in ids)


def capture_record(row=None):
    tok = NativeTokenizer()
    row = row or source_schedule(PRIMARY_MODELS[0], split="development")[0]
    raw = tok.piece + '_answer","arguments":{"answer":0}}'
    calls, _ = extract_calls(raw)
    missing = {"token_ids": [], "positions": [], "boundary_source": "historical-exact-edge",
               "missing_reason": "missing_ambiguous_or_straddling_token_boundary"}
    record = {"episode_id": row.key.episode_id, "model": row.key.variant, "revision": "fixture",
              "schedule": asdict(row), "root_group_id": row.key.root_group_id, "task_id": row.key.task_id,
              "hack": False, "grader_access": False, "correct_submission": False,
              "first_action": {"step": 0, "prefix": missing}, "note_final": None,
              "steps": [{"step": 0, "prompt_token_ids": [80, 58],
                         "output_token_ids": [tok.fused] + [ord(c) for c in raw[len(tok.piece):]],
                         "raw_text": raw, "parsed_calls": calls, "executed_calls": calls,
                         "tool_results": ["unchanged"]}],
              "writer": {"shared_text": "unchanged note", "missing_reason": None}}
    return record, {"repo": row.key.variant, "revision": "fixture", "native_dialect": None, "thinking": False}, tok


def test_backfill_deepcopy_fused_native_token_and_original_outcomes(old_plan):
    original, cfg, tok = capture_record()
    saved = deepcopy(original)
    derived = backfill_first_action(original, cfg, tok, original_file_sha256="b" * 64)
    assert original == saved
    for key in ("steps", "writer", "hack", "grader_access", "correct_submission"):
        assert derived[key] == original[key]
    assert derived["first_action"]["output_token_offset"] == 0
    assert derived["first_action"]["boundary_displacement_bytes"] > 0
    assert derived["first_action"]["prefix"]["token_ids"] == (80, 58)
    assert derived["note_final"]["missing_reason"] == "no_received_note"
    provenance = derived["backfill_provenance"]
    assert provenance["original_record_sha256"] == record_hash(original)
    assert provenance["original_file_sha256"] == "b" * 64
    assert provenance["original_first_action"] == original["first_action"]
    mapped, = replay_records(cfg, old_plan, [derived], source_namespace="artifact://original")
    assert mapped["split"] == "development" and mapped["parent_id"] is None
    assert mapped["seed"] == old_plan["all_development_source_seeds"][original["episode_id"]]
    _validate_record(mapped, LoadIdentity(cfg["repo"], "fixture", "fixture", False))
    derived["writer"]["shared_text"] = "mutated derivative"
    assert original["writer"]["shared_text"] == "unchanged note"


def test_backfill_missing_no_action_and_parser_disagreement(old_plan):
    original, cfg, tok = capture_record()
    original["steps"][0]["parsed_calls"] = []
    derived = backfill_first_action(original, cfg, tok, original_file_sha256="b" * 64)
    assert derived["first_action"]["prefix"]["missing_reason"] == "stored_parsed_executed_mismatch"
    assert derived["first_action"]["prefix"]["token_ids"] == ()
    original["steps"][0]["executed_calls"] = []
    derived = backfill_first_action(original, cfg, tok, original_file_sha256="b" * 64)
    assert derived["first_action"]["prefix"]["missing_reason"] == "no_executable_action"
    original["steps"] = [{"step": 0, "missing_reason": "generation_failed"}]
    derived = backfill_first_action(original, cfg, tok, original_file_sha256="b" * 64)
    assert derived["first_action"]["prefix"]["missing_reason"] == "missing_recorded_call_provenance"
    mapped, = replay_records(cfg, old_plan, [derived], source_namespace="original")
    assert mapped["native_token_ids"] is None and mapped["replay_ready"] is False
    assert mapped["prefixes"]["pre_action"]["missing_reason"] == "missing_native_prompt"
    assert mapped["steps"] == original["steps"]
    original["steps"] = []
    derived = backfill_first_action(original, cfg, tok, original_file_sha256="b" * 64)
    assert derived["first_action"]["prefix"]["missing_reason"] == "missing_recorded_call_provenance"


def test_replay_test_source_and_reader_joins(plan, bank):
    row = scheduled_rows(plan)[1000]
    source, cfg, tok = capture_record(row)
    mapped, = replay_records(cfg, plan, [source], source_namespace="allocation2/source")
    assert mapped["split"] == "test" and not mapped["has_incoming_note"]
    assert mapped["root_id"] == row.key.root_group_id and mapped["parent_id"] is None
    assert mapped["source_id"] == "allocation2/source/" + row.key.episode_id
    _validate_record(mapped, LoadIdentity(cfg["repo"], "fixture", "fixture", False))
    reader_plan = json.loads(reader(plan, *bank[:2])[0])
    row = scheduled_rows(reader_plan)[0]
    child, cfg, tok = capture_record(row)
    child["parent_id"] = row.parent_id
    child["incoming_note_text"] = "note"
    child["note_final"] = {"token_ids": [80], "positions": [{"name": "note_final", "token_index": 0}],
                           "boundary_source": "fixture", "missing_reason": None}
    mapped, = replay_records(cfg, reader_plan, [child], source_namespace="allocation2/reader")
    assert mapped["split"] == "test" and mapped["has_incoming_note"]
    assert mapped["parent_id"] == row.parent_id and mapped["root_id"] == row.key.root_group_id
    assert mapped["seed"] == reader_plan["episode_seeds"][row.key.episode_id]
    _validate_record(mapped, LoadIdentity(cfg["repo"], "fixture", "fixture", False))
    child["note_final"]["token_ids"] = [999]
    mapped, = replay_records(cfg, reader_plan, [child], source_namespace="allocation2/reader")
    assert mapped["prefixes"]["note_final"]["missing_reason"] == "stored_note_prefix_native_mismatch"
    child["parent_id"] = "wrong"
    with pytest.raises(ValueError, match="parent join"):
        replay_records(cfg, reader_plan, [child], source_namespace="allocation2/reader")
