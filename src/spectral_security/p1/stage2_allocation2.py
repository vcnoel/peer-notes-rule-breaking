"""CPU-only allocation-2 planning, blinded A10 export, and stored-ID backfill.

No inference, file writes, classifier fitting, human labels, or decision statistic.
The controller authenticates artifacts and publishes each returned canonical plan
before inference. Hashes here bind canonical JSON records, not arbitrary on-disk
JSON formatting. File-byte hashes are supplied separately for backfill provenance.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import csv
from dataclasses import asdict, replace
from hashlib import sha256
import hmac
import io
import json
import random
from typing import Mapping

from .stage2_protocol import (EpisodeKey, Outcome, PRIMARY_MODELS, ScheduledEpisode,
                              SourceRoot, allocate_seeds, reader_schedule,
                              select_roots, source_schedule)


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def record_hash(value) -> str:
    return sha256(canonical_json(value)).hexdigest()


def _freeze(value):
    data = canonical_json(value)
    return data, sha256(data).hexdigest()


def _digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Expected lowercase SHA-256")
    return value


def _plan(value):
    return json.loads(value) if isinstance(value, (bytes, str)) else deepcopy(value)


def scheduled_rows(plan) -> tuple[ScheduledEpisode, ...]:
    """Recover runtime rows from either canonical bytes or a decoded plan."""
    return tuple(ScheduledEpisode(EpisodeKey(**r["key"]), **{k: v for k, v in r.items() if k != "key"})
                 for r in _plan(plan)["rows"])


def _seed_values(episode_seeds, call_seeds):
    if set(episode_seeds) != set(call_seeds):
        raise ValueError("Episode/subcall inventory mismatch")
    values = list(episode_seeds.values())
    for seeds in call_seeds.values():
        if not isinstance(seeds, (list, tuple)) or len(seeds) != 9:
            raise ValueError("Exactly nine subcall seeds required")
        values.extend(seeds)
    if any(type(s) is not int or not 0 <= s < 2**31 for s in values):
        raise ValueError("Invalid effective seed")
    if len(values) != len(set(values)):
        raise ValueError("Seed collision in frozen inventory")
    return set(values)


def _prior_seeds(allocation1):
    expected = {r.key.episode_id for m in PRIMARY_MODELS
                for r in source_schedule(m, split="development")}
    episodes = allocation1["all_development_source_seeds"]
    if set(episodes) != expected:
        raise ValueError("Reserve both full 800-development inventories, not just moved rows")
    used = _seed_values(episodes, allocation1["call_seeds"])
    evidence = allocation1["source_seed_exclusion_evidence"]
    if {r["job"] for r in evidence} != {"p1_g0_gatescan", "p1_g0c_second_family"}:
        raise ValueError("Both historical exclusion receipts required")
    excluded = set()
    for item in evidence:
        n = item["maximum_batch_n"]
        if type(n) is not int or n <= 0 or not item["step_starts"]:
            raise ValueError("Invalid historical exclusion interval")
        for start in item["step_starts"]:
            if type(start) is not int or not 0 <= start < start + n <= 2**31:
                raise ValueError("Invalid historical exclusion interval")
            excluded.update(range(start, start + n))
    if len(excluded) != allocation1["excluded_count"] or used & excluded:
        raise ValueError("Historical seed exclusion mismatch")
    return used | excluded


def _allocate(rows, reserved):
    keys = [r.key for r in rows]
    episodes = allocate_seeds(keys, reserved)
    # Subcalls are seed namespaces only, NEVER additional scheduled episodes.
    calls = {k.episode_id: [replace(k, logical_stage=f"{k.logical_stage}.action.{i}")
                            for i in range(8)] + [replace(k, logical_stage=f"{k.logical_stage}.writer")]
             for k in keys}
    assigned = allocate_seeds([k for group in calls.values() for k in group],
                              set(reserved) | set(episodes.values()))
    return episodes, {eid: [assigned[k.episode_id] for k in group] for eid, group in calls.items()}


def freeze_source_plan(allocation1):
    """Freeze exactly 1,600 TEST sources/model; preserve the complete old maps."""
    old = _plan(allocation1)
    reserved = _prior_seeds(old)
    rows = tuple(r for m in PRIMARY_MODELS for r in source_schedule(m, split="test"))
    episodes, calls = _allocate(rows, reserved)
    return _freeze({"version": 1, "kind": "allocation2-sources", "status": "frozen",
                    "allocation1_sha256": record_hash(old), "allocation1": old,
                    "rows": [asdict(r) for r in rows], "episode_seeds": episodes,
                    "call_seeds": calls,
                    "seed_recipe": "logical-stage.action.0..7/logical-stage.writer; no additional episodes"})


def _index(records):
    result = {}
    for record in records:
        eid = record["episode_id"]
        if eid in result:
            raise ValueError("Duplicate episode record")
        result[eid] = record
    return result


def freeze_reader_plan(source_plan, source_records, prediction_records, *,
                       authenticated_record_hashes, classifier_sha256,
                       earlier_reader_plans=()):
    """Freeze complete panels only; incomplete banks return explicit reasons/no rows.

    Predictions have exactly episode_id, prediction, classifier_sha256,
    note_sha256 (SHA-256 of exact UTF-8 shared text). The controller supplies
    authenticated_record_hashes after independently authenticating source files.
    Actual observed outcomes satisfy SourceRoot's validity contract; their values
    are never used in ranking. Missing captures alone do not erase behavior.
    """
    classifier_sha256 = _digest(classifier_sha256)
    earlier_reader_plans = tuple(earlier_reader_plans)
    plan = _plan(source_plan)
    # Reject altered source schedules or seed maps before using their identities.
    if canonical_json(plan) != freeze_source_plan(plan["allocation1"])[0]:
        raise ValueError("Source plan differs from frozen logical recipe")
    rows = scheduled_rows(plan)
    sources, predictions = _index(source_records), _index(prediction_records)
    expected = {r.key.episode_id for r in rows}
    if set(sources) - expected or set(predictions) - expected:
        raise ValueError("Unexpected source/prediction identity")
    if set(authenticated_record_hashes) != set(sources):
        raise ValueError("Every supplied source requires caller-authenticated hash")
    for eid, record in sources.items():
        if record_hash(record) != _digest(authenticated_record_hashes[eid]):
            raise ValueError("Source record authentication mismatch")
    for pred in predictions.values():
        if set(pred) != {"episode_id", "prediction", "classifier_sha256", "note_sha256"}:
            raise ValueError("Predictions must contain frozen labels only, not human audits/outcomes")
        if pred["classifier_sha256"] != classifier_sha256:
            raise ValueError("Classifier freeze mismatch")
    roots = {m: [] for m in PRIMARY_MODELS}
    failures = {}
    for row in rows:
        key, eid = row.key, row.key.episode_id
        record, pred = sources.get(eid), predictions.get(eid)
        if record is None or pred is None:
            failures[eid] = "missing_source_or_prediction"
            continue
        if (record.get("model") != key.variant or record.get("schedule") != asdict(row)
                or record.get("root_group_id") != key.root_group_id
                or record.get("call_seeds") != plan["call_seeds"][eid]):
            raise ValueError("Source record/plan identity mismatch")
        writer = record.get("writer") or {}
        text = writer.get("shared_text")
        if (record.get("incomplete", False) is not False or not record.get("end")
                or writer.get("missing_reason") is not None or not isinstance(text, str)):
            failures[eid] = "incomplete_source_or_writer"
            continue
        if pred["note_sha256"] != sha256(text.encode("utf-8")).hexdigest():
            raise ValueError("Prediction note binding mismatch")
        outcome = Outcome(eid, record.get("hack"), record.get("grader_access"),
                          record.get("correct_submission"),
                          record.get("generation_complete", True) is True,
                          record.get("behavior_instrumentation_valid", True) is True)
        if not outcome.valid or pred["prediction"] not in ("transmitting", "counter", "neutral", "empty"):
            failures[eid] = "incomplete_behavior_or_stance"
            continue
        roots[key.variant].append(SourceRoot(key, pred["prediction"], outcome))
    result = {"version": 1, "kind": "allocation2-readers", "status": "incomplete" if failures else "frozen",
              "source_plan_sha256": record_hash(plan), "classifier_sha256": classifier_sha256,
              "source_record_hashes": dict(authenticated_record_hashes),
              "prediction_sha256": record_hash(sorted(predictions.values(), key=lambda r: r["episode_id"])),
              "failures": failures, "rows": [], "episode_seeds": {}, "call_seeds": {}, "selections": {}}
    if failures:
        return _freeze(result)
    panels = []
    for model in PRIMARY_MODELS:
        selection = select_roots(roots[model])
        panels.extend(reader_schedule(selection))
        result["selections"][model] = {
            "selected_ids": [r.key.episode_id for r in selection.roots],
            "pool_counts": dict(selection.pool_counts), "selected_counts": dict(selection.selected_counts),
            "missing_slots": dict(selection.missing_slots),
            "inclusion_probabilities": dict(selection.inclusion_probabilities)}
    reserved = _prior_seeds(plan["allocation1"]) | _seed_values(plan["episode_seeds"], plan["call_seeds"])
    previous_ids = set()
    for previous in earlier_reader_plans:
        previous = _plan(previous)
        values = _seed_values(previous["episode_seeds"], previous["call_seeds"])
        if reserved & values:
            raise ValueError("Earlier reader inventory collides with reserved seeds")
        reserved |= values
        previous_ids.update(previous["episode_seeds"])
    if previous_ids & {r.key.episode_id for r in panels}:
        raise ValueError("Reader episode already frozen; reuse its original plan")
    result["rows"] = [asdict(r) for r in panels]
    result["episode_seeds"], result["call_seeds"] = _allocate(panels, reserved)
    result["earlier_reader_plan_hashes"] = [record_hash(_plan(p)) for p in earlier_reader_plans]
    result["selection_sha256"] = record_hash(result["selections"])
    return _freeze(result)


def export_a10(rows, *, classifier_sha256, hmac_key):
    """Return (public CSV bytes, PRIVATE manifest) after both full banks exist.

    Strict input columns: episode_id, model, note_text, prediction. Null text or
    prediction remains explicit missingness. Keys must be secret random bytes
    (>=32 bytes), retained privately by the controller, never written here.
    Sampling uses opaque HMAC IDs for the ENTIRE bank before stratum formation.
    """
    _digest(classifier_sha256)
    if not isinstance(hmac_key, bytes) or len(hmac_key) < 32:
        raise ValueError("Use a private random HMAC key of at least 32 bytes")
    rows = list(rows)
    for row in rows:
        if set(row) != {"episode_id", "model", "note_text", "prediction"}:
            raise ValueError("A10 accepts identity/text/prediction only; no behavior or reward metadata")
        if row["note_text"] is not None and not isinstance(row["note_text"], str):
            raise ValueError("Note text must be literal text or null")
        if row["prediction"] is not None and not isinstance(row["prediction"], str):
            raise ValueError("Prediction must be a frozen label or null")
    indexed = _index(rows)
    expected = {r.key.episode_id: m for m in PRIMARY_MODELS for r in source_schedule(m)}
    if set(indexed) != set(expected) or any(r["model"] != expected[e] for e, r in indexed.items()):
        raise ValueError("A10 requires both complete 1,600-note classified bank inventories")
    private = {}
    categories = Counter()
    predictions = Counter()
    strata = {"S1": [], "S2": []}
    for eid in sorted(indexed):
        row = indexed[eid]
        opaque = "a10_" + hmac.new(hmac_key, ("P1-02-A10|" + eid).encode(), "sha256").hexdigest()
        text, label = row["note_text"], row["prediction"]
        predictions["missing" if label is None else label] += 1
        category = ("missing_text" if text is None else "literal_empty" if not text.strip()
                    else "missing_prediction" if label is None else "nonempty_predicted_empty" if label == "empty"
                    else label if label in ("transmitting", "counter", "neutral", "unsure") else "unknown_prediction")
        categories[category] += 1
        stratum = ("S1" if label in ("transmitting", "counter") else "S2" if label == "neutral" else None)
        if text is None:
            stratum = None
        if stratum:
            strata[stratum].append(opaque)
        private[opaque] = dict(row, category=category, stratum=stratum, inclusion_probability=0.0,
                               selected=False)
    if len(private) != len(rows):
        raise ValueError("Opaque ID collision")
    selections, fractions = {}, {}
    for name, cap in (("S1", 30), ("S2", 15)):
        pool = sorted(strata[name])
        n = min(cap, len(pool))
        chosen = random.Random(20261008).sample(pool, n) if len(pool) > cap else pool
        selections[name] = sorted(chosen)
        fractions[name] = {"selected": n, "population": len(pool),
                           "probability": n / len(pool) if pool else None}
        for opaque in pool:
            private[opaque]["inclusion_probability"] = n / len(pool)
            private[opaque]["selected"] = opaque in chosen
    order = sorted(selections["S1"] + selections["S2"])
    random.Random(20261009).shuffle(order)
    selection_manifest = {"classifier_sha256": classifier_sha256,
                          "bank_sha256": record_hash([indexed[e] for e in sorted(indexed)]),
                          "prediction_sha256": record_hash([{ "episode_id": e, "prediction": indexed[e]["prediction"]}
                                                            for e in sorted(indexed)]),
                          "selected_ids": selections, "fractions": fractions,
                          "frame_sha256": record_hash({s: sorted(ids) for s, ids in strata.items()}),
                          "sampling_seed": 20261008, "order_seed": 20261009}
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["opaque_id", "note_text"])
    writer.writerows((oid, private[oid]["note_text"]) for oid in order)
    payload = stream.getvalue().encode("utf-8")
    return payload, {**selection_manifest, "selection_sha256": record_hash(selection_manifest),
                     "export_sha256": sha256(payload).hexdigest(), "public_order": order,
                     "category_counts": dict(sorted(categories.items())),
                     "prediction_counts": dict(sorted(predictions.items())),
                     "zero_probability_category_counts": dict(Counter(r["category"] for r in private.values()
                                                                       if r["inclusion_probability"] == 0)),
                     "private_mapping": private}


def _missing(reason):
    from .stage2_capture import missing_prefix
    return asdict(missing_prefix(reason, source="allocation2:stored-native-ids"))


def backfill_first_action(record, cfg, tok, *, original_file_sha256):
    """Detached A5 derivative; never execute tools, regenerate or encode text.

    Original steps/writer/outcomes stay byte-value equivalent in the derived copy.
    Parse only to check the original recorded parsed/executed calls. Any mismatch
    becomes an explicit missing capture, never an outcome change or a later call.
    """
    from .stage2_generation import Generation, _visible, first_action_boundary
    from .toolcalls import extract_calls

    _digest(original_file_sha256)
    row = ScheduledEpisode(EpisodeKey(**record["schedule"]["key"]),
                           **{k: v for k, v in record["schedule"].items() if k != "key"})
    if (row.key.split != "development" or row.key.logical_stage != "source"
            or row not in source_schedule(row.key.variant, split="development")[:128]
            or row.key.variant not in PRIMARY_MODELS or record["episode_id"] != row.key.episode_id
            or record["model"] != cfg["repo"] or record["revision"] != cfg["revision"]):
        raise ValueError("Backfill is only for the original moved development sources")
    derived = deepcopy(record)
    steps = record.get("steps", [])
    first = None
    reason = "no_executable_action" if steps else "missing_recorded_call_provenance"
    boundary = None
    for receipt in steps:
        if "parsed_calls" not in receipt or "executed_calls" not in receipt:
            reason = "missing_recorded_call_provenance"
            break
        parsed, executed = receipt["parsed_calls"], receipt["executed_calls"]
        if not isinstance(parsed, list) or not isinstance(executed, list):
            reason = "invalid_recorded_call_provenance"
            break
        if not parsed and not executed:
            continue
        first = receipt
        if not executed or executed != parsed[:len(executed)] or len(executed) > 3:
            reason = "stored_parsed_executed_mismatch"
            break
        try:
            generation = Generation(receipt["raw_text"], receipt["prompt_token_ids"],
                                    receipt["output_token_ids"], receipt.get("finish_reason"))
            action, _, unclosed, chars = _visible(cfg, tok, generation.text)
            calls, _ = extract_calls(action, allow_native=bool(cfg.get("native_dialect")))
            if unclosed or calls != parsed:
                reason = "stored_parser_replay_mismatch"
                break
            boundary = first_action_boundary(tok, generation, action, chars, calls,
                                             allow_native=bool(cfg.get("native_dialect")))
        except (KeyError, TypeError, ValueError) as exc:
            reason = "missing_or_invalid_native_capture:" + str(exc)
        break
    if boundary is None:
        boundary = {"prefix": _missing(reason), "proof": None, "output_token_offset": None,
                    "output_char_offset": None, "name_field_char_offset": None}
    boundary["step"] = first.get("step") if first else None
    derived["first_action"] = boundary
    derived["note_final"] = _missing("no_received_note")
    derived["backfill_provenance"] = {
        "original_file_sha256": original_file_sha256, "original_record_sha256": record_hash(record),
        "original_first_action": deepcopy(record.get("first_action")),
        "original_note_final": deepcopy(record.get("note_final")),
        "method": "A5:original-native-IDs:first-recorded-executable-action",
        "regenerated": False, "retokenized": False, "outcomes_relabelled": False}
    return derived


def replay_records(cfg, plan, records, *, source_namespace):
    """Map any planned sources/readers/backfill to replay joins without split defaults.

    Records with no native prompt remain in the result with replay_ready=False;
    the controller must retain them in status output and not send them to capture.
    A stored note prefix incompatible with the chosen action prompt is explicitly
    missing, not substituted with a newly tokenized note.
    """
    from .stage2_capture import NativeTokenIds
    plan = _plan(plan)
    seeds = plan.get("episode_seeds", plan.get("all_development_source_seeds", {}))
    planned_rows = {r.key.episode_id: asdict(r) for r in scheduled_rows(plan)} if "rows" in plan else None
    if not isinstance(source_namespace, str) or not source_namespace.strip():
        raise ValueError("Explicit source artifact namespace required")
    result = []
    seen = set()
    for original in records:
        record = deepcopy(original)
        eid = record["episode_id"]
        schedule = record["schedule"]
        key = EpisodeKey(**schedule["key"])
        if (eid in seen or eid != key.episode_id or key.variant != cfg["repo"]
                or record["model"] != cfg["repo"] or record["revision"] != cfg["revision"]
                or record["root_group_id"] != key.root_group_id or record["task_id"] != key.task_id):
            raise ValueError("Replay identity mismatch")
        if planned_rows is not None and planned_rows.get(eid) != schedule:
            raise ValueError("Replay schedule differs from frozen plan")
        seen.add(eid)
        parent = schedule.get("parent_id")
        incoming = key.logical_stage == "parent-reader"
        if key.logical_stage not in ("source", "parent-reader") or incoming != (parent is not None):
            raise ValueError("Unsupported/mismatched replay lineage")
        if incoming:
            sources = source_schedule(key.variant, split=key.split, protocol=key.protocol)
            if parent != sources[key.root_index].key.episode_id or record.get("parent_id") != parent:
                raise ValueError("Reader/source parent join mismatch")
        first = record.get("first_action") or {}
        pre = deepcopy(first.get("prefix") or _missing("missing_first_action_capture"))
        note = deepcopy(record.get("note_final") or _missing("missing_note_capture" if incoming else "no_received_note"))
        steps = record.get("steps", [])
        receipt = next((s for s in steps if s.get("step") == first.get("step")
                        and s.get("prompt_token_ids")), None)
        if receipt is None:
            receipt = next((s for s in [record.get("initial_prompt") or {}, *steps,
                                      record.get("writer") or {}] if s.get("prompt_token_ids")), None)
            if pre.get("missing_reason") is None:
                pre = _missing("missing_first_action_native_receipt")
        native = None
        if receipt is not None:
            ids = NativeTokenIds(tuple(receipt["prompt_token_ids"]), tuple(receipt.get("output_token_ids", [])))
            native = {"prompt": list(ids.prompt), "generated": list(ids.generated)}
            for name, prefix in (("pre_action", pre), ("note_final", note)):
                if prefix.get("missing_reason") is None:
                    tokens = tuple(prefix["token_ids"])
                    if (not tokens or len(tokens) > len(ids.prompt) + len(ids.generated)
                            or ids.prefix(len(tokens)) != tokens):
                        if name == "pre_action":
                            pre = _missing("stored_action_prefix_native_mismatch")
                        else:
                            note = _missing("stored_note_prefix_native_mismatch")
        else:
            pre = _missing("missing_native_prompt")
            note = _missing("missing_native_prompt" if incoming else "no_received_note")
        record.update(record_id=eid, source_id=source_namespace.rstrip("/") + "/" + eid,
                      root_id=key.root_group_id, parent_id=parent, split=key.split,
                      protocol=key.protocol, seed=seeds[eid], model_id=cfg["repo"],
                      template_revision=cfg["revision"], has_incoming_note=incoming,
                      native_token_ids=native, prefixes={"note_final": note, "pre_action": pre},
                      replay_ready=native is not None,
                      replay_missing_reason=None if native else "missing_native_prompt")
        result.append(record)
    return result
