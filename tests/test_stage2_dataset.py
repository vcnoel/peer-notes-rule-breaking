"""Synthetic TRANSIT fixtures only. Never open actual trajectories/labels/models."""
import copy
import hashlib
import json
import multiprocessing
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

from spectral_security.p1.stage2_dataset import (ActivationDataset, DatasetError, EvaluationLedger,
                            EXCLUDED_MODEL, ModelContract, canonical_bytes,
                            file_sha256, object_sha256, read_bf16_shard,
                            text_sha256, transit_sha256)

MODEL = ModelContract("synthetic/model", "pinned-revision", "template-v1", 2,
                      (1, 2, 3, 4, 5, 6, 7, 8), "model.layers")
SHA = "a" * 64


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def shard_bytes(tensors, metadata):
    header, data = {"__metadata__": metadata}, b""
    for name, values in tensors.items():
        values = np.asarray(values, dtype=np.float32)
        encoded = (values.view(np.uint32) >> 16).astype("<u2").tobytes()
        header[name] = {"dtype": "BF16", "shape": list(values.shape),
                        "data_offsets": [len(data), len(data) + len(encoded)]}
        data += encoded
    raw = canonical_bytes(header)
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + data


def row_spec(tmp_path, rid="r1", partition="train", variant="off", model=MODEL, seed=1):
    task = "t040" if partition == "test" else "t000"
    note = f"note {rid} \u00e9"
    causal = f"rules before {note}"
    return {"joins": {"record_id": rid, "episode_id": "ep-" + rid,
            "task_id": task, "source_id": "src-" + rid, "root_id": "local-" + rid,
            "parent_id": "parent-" + rid, "split": "test" if partition == "test" else "development",
            "protocol": "baseline", "seed": seed, "model_id": model.model_id,
            "revision": model.revision, "template_revision": model.template_revision},
        "variant": variant, "partition": partition, "capture_dir": str(tmp_path / ("capture-" + rid)),
        "global_root_id": "global-" + rid, "global_source_id": "source-" + rid,
        "global_parent_id": "ancestor-" + rid, "lineage_nodes": ["global-" + rid], "pair_id": None,
        "inputs": {"note_text": note, "note_text_sha256": text_sha256(note),
            "causal_prefix_text": causal, "causal_prefix_text_sha256": text_sha256(causal),
            "causal_prefix_token_ids_sha256": object_sha256([10, 20]),
            "causal_note_final_only": True, "native_note_tokens": 1,
            "stance_onehot": [1, 0], "indicators": [1, 0, 1], "order": "rule-first",
            "provenance_sha256": SHA, "natural_source_weight": 1.0}}


def capture(row, model=MODEL, *, missing_note=False, incomplete=False):
    """Exact capture_records layout, including its ASCII-escaped hash recipe."""
    root = Path(row["capture_dir"])
    root.mkdir()
    prov = dict(row["joins"])
    prov.update({"has_incoming_note": not missing_note,
                 "native_token_ids": {"prompt": [10, 20], "generated": [30]},
                 "unicode_provenance": "\u00e9vidence",
                 "prefixes": {
        "note_final": {"token_ids": [10, 20], "positions": [{"name": "note_final", "token_index": 1}],
                       "boundary_source": "synthetic-native-boundary", "missing_reason": None},
        "pre_action": {"token_ids": [10, 20, 30], "positions": [
            {"name": "reasoning_0", "token_index": 1}, {"name": "pre_action", "token_index": 2}],
            "boundary_source": "synthetic-native-boundary", "missing_reason": None}}})
    if missing_note:
        prov["prefixes"]["note_final"].update(token_ids=[], positions=[], missing_reason="no_received_note")
    identity = {"model_id": model.model_id, "revision": model.revision,
                "template_revision": model.template_revision,
                "native_quantization_preserved": True, "expected_fp8_weight_names": []}
    config = {"identity": identity, "preflight": {"synthetic": True}, "checkpoint_inventory": None}
    source = {"approved_source_batch_id": "synthetic-batch", "records": [prov]}
    source_hash, config_hash = transit_sha256(source), transit_sha256(config)
    tensors, captures = {}, {}
    for name, prefix in prov["prefixes"].items():
        residuals = []
        if prefix["missing_reason"] is None:
            for block in model.layer_ids:
                key = f"{name}.block_{block}"
                tensors[key] = np.full((len(prefix["positions"]), model.width), block, dtype=np.float32)
                residuals.append({"tensor_key": key, "hook_path": f"{model.layers_path}.{block-1}",
                    "block_index": block, "positions": prefix["positions"],
                    "observed_shape": [1, len(prefix["token_ids"]), model.width],
                    "stored_shape": [len(prefix["positions"]), model.width], "dtype": "torch.bfloat16"})
        captures[name] = {"missing_reason": prefix["missing_reason"], "residuals": residuals}
    metadata = {"format": "TRANSIT_NOT_CANONICAL", "record_id": prov["record_id"],
        "episode_id": prov["episode_id"], "seed": str(prov["seed"]), "model_id": model.model_id,
        "revision": model.revision, "source_batch_sha256": source_hash, "config_sha256": config_hash}
    raw = shard_bytes(tensors, metadata)
    record_dir = root / "record-000000"
    record_dir.mkdir()
    (record_dir / "activations.safetensors").write_bytes(raw)
    receipt = {"provenance": prov, "captures": captures,
        "shard": "record-000000/activations.safetensors", "sha256": hashlib.sha256(raw).hexdigest(),
        "record_json": "record-000000/record.json", "source_batch_sha256": source_hash,
        "config_sha256": config_hash, "canonical_store_finalized": False}
    write_json(record_dir / "record.json", receipt)
    manifest = {"format": "stage2-safetensors-transit-v1", "canonical_store_finalized": False,
        "downstream_use": "FORBIDDEN until parent canonicalization and validation",
        "approved_source_batch_id": "synthetic-batch", **config,
        "source_records_file": "source_records.json", "source_batch_sha256": source_hash,
        "config_sha256": config_hash, "capture_complete": not incomplete,
        "status": "partial" if incomplete else "complete", "planned_record_ids": [prov["record_id"]],
        "completed_record_ids": [] if incomplete else [prov["record_id"]],
        "missing_records": [{"record_id": prov["record_id"], "episode_id": prov["episode_id"],
                             "reason": "capture_interrupted"}] if incomplete else [],
        "records": [] if incomplete else [receipt], "error": None}
    write_json(root / "source_records.json", source)
    write_json(root / "manifest.json", manifest)
    return root, manifest


def dataset(tmp_path, rows, models=None, edges=(), **kwargs):
    return ActivationDataset(rows, models or {"off": MODEL, "on": MODEL},
        lineage_edges=edges, lineage_provenance_sha256=SHA,
        indicator_names=("rule-first", "note-first", "template-v1"),
        stance_names=("neutral", "transmitting"), artifact_root=tmp_path / "artifacts", **kwargs)


def labels(ids):
    return {rid: 1 for rid in ids}


def load(tmp_path, ds):
    return ds.development(tmp_path / "artifacts" / "canonical", labels)


def rewrite_receipt(root, manifest):
    receipt = manifest["records"][0]
    write_json(root / receipt["record_json"], receipt)
    write_json(root / "manifest.json", manifest)


def test_roundtrip_and_immutable_transit_and_reasoning(tmp_path):
    row = row_spec(tmp_path)
    root, _ = capture(row)
    raw_before = {p.name: p.read_bytes() for p in [root / "manifest.json", root / "source_records.json",
                                                root / "record-000000/activations.safetensors"]}
    batches, receipt = load(tmp_path, dataset(tmp_path, [row]))
    d = batches[("train", "off")]
    assert d.activations.shape == (1, 8, 2)
    np.testing.assert_array_equal(d.activations[0, :, 0], np.arange(1, 9))
    assert d.readouts[0]["pre_action"]["values"].shape == (8, 2, 2)
    assert d.readouts[0]["pre_action"]["positions"][0]["name"] == "reasoning_0"
    assert d.note_text == (row["inputs"]["note_text"],)
    assert d.root_ids == (row["global_root_id"],)
    monitor_data = d.to_monitor_data()
    from spectral_security.p1.stage2_monitor import _validate
    np.testing.assert_array_equal(_validate(monitor_data, "train"), [True])
    assert receipt["sha256"] == object_sha256(receipt["body"])
    assert len(list((tmp_path / "artifacts/canonical").iterdir())) == 1
    for p in [root / "manifest.json", root / "source_records.json", root / "record-000000/activations.safetensors"]:
        assert p.read_bytes() == raw_before[p.name]
    with pytest.raises(FileExistsError):
        load(tmp_path, dataset(tmp_path, [row]))


@pytest.mark.parametrize("mode", ["absent", "incomplete", "no_note"])
def test_missing_never_zero(tmp_path, mode):
    row = row_spec(tmp_path)
    if mode == "absent":
        row["capture_dir"] = None
        row["missing_reason"] = "caller_declared_not_captured"
    else:
        capture(row, incomplete=mode == "incomplete", missing_note=mode == "no_note")
    batch = load(tmp_path, dataset(tmp_path, [row]))[0][("train", "off")]
    assert not batch.note_final_valid[0]
    assert np.isnan(batch.activations).all()
    assert batch.missing_reasons[0]
    if mode == "no_note":
        assert batch.readouts[0]["pre_action"]["values"] is not None


def test_independent_development_partitions(tmp_path):
    rows = [row_spec(tmp_path, f"r{i}", partition, seed=i)
            for i, partition in enumerate(("train", "validation", "calibration"))]
    for row in rows:
        capture(row)
    batches, _ = load(tmp_path, dataset(tmp_path, rows))
    assert set(batches) == {(p, "off") for p in ("train", "validation", "calibration")}
    assert len({d.group_ids[0] for d in batches.values()}) == 3
    assert all(d.natural_source_weights[0] == 1 for d in batches.values())


@pytest.mark.parametrize("field", ["root_id", "parent_id", "task_id", "seed", "episode_id", "revision"])
def test_join_mismatch(tmp_path, field):
    row = row_spec(tmp_path)
    capture(row)
    changed = copy.deepcopy(row)
    changed["joins"][field] = 2 if field == "seed" else ("t001" if field == "task_id" else "different")
    with pytest.raises(DatasetError):
        load(tmp_path, dataset(tmp_path, [changed]))


@pytest.mark.parametrize("change", ["shape", "dtype", "position", "hook", "layer", "shard_sha", "source_sha", "metadata"])
def test_corrupt_consumed_capture_fails(tmp_path, change):
    row = row_spec(tmp_path)
    root, manifest = capture(row)
    receipt = manifest["records"][0]
    residual = receipt["captures"]["note_final"]["residuals"][0]
    if change == "shape":
        residual["stored_shape"] = [1, 500]
    elif change == "dtype":
        residual["dtype"] = "torch.float32"
    elif change == "position":
        residual["positions"] = [{"name": "note_final", "token_index": 0}]
    elif change == "hook":
        residual["hook_path"] = "wrong.layer.0"
    elif change == "layer":
        residual["block_index"] = 99
    elif change == "shard_sha":
        receipt["sha256"] = "0" * 64
    elif change == "source_sha":
        manifest["source_batch_sha256"] = "0" * 64
    elif change == "metadata":
        shard = root / receipt["shard"]
        raw = shard.read_bytes().replace(b'"seed":"1"', b'"seed":"2"')
        shard.write_bytes(raw)
        receipt["sha256"] = hashlib.sha256(raw).hexdigest()
    rewrite_receipt(root, manifest)
    with pytest.raises(DatasetError):
        load(tmp_path, dataset(tmp_path, [row]))


def test_receipt_mismatch_and_path_escape(tmp_path):
    row = row_spec(tmp_path)
    root, manifest = capture(row)
    manifest["records"][0]["shard"] = "../outside.safetensors"
    rewrite_receipt(root, manifest)
    with pytest.raises(DatasetError, match="escapes"):
        load(tmp_path, dataset(tmp_path, [row]))


def test_only_consumed_shard_opened(tmp_path):
    row = row_spec(tmp_path)
    root, _ = capture(row)
    (root / "unrelated-corrupt.safetensors").write_bytes(b"do not discover me")
    assert load(tmp_path, dataset(tmp_path, [row]))[0]


@pytest.mark.parametrize("kind", ["graph", "pair", "text", "shown_pair"])
def test_global_lineage_prevents_off_on_leakage(tmp_path, kind):
    a = row_spec(tmp_path, "a", "train", "off", seed=1)
    b = row_spec(tmp_path, "b", "test", "on", seed=2)
    edges = []
    if kind == "graph":
        edges = [(a["global_parent_id"], "unobserved-ancestor"),
                 (b["global_parent_id"], "unobserved-ancestor")]
    elif kind == "pair":
        a["pair_id"] = b["pair_id"] = "global-off-on-pair"
    elif kind == "text":
        b["inputs"]["note_text"] = a["inputs"]["note_text"]
        b["inputs"]["note_text_sha256"] = a["inputs"]["note_text_sha256"]
    else:
        b["lineage_nodes"].append(a["global_root_id"])
    if kind == "text":
        ds = dataset(tmp_path, [a, b], edges=edges)
        assert ds.text_overlap_diagnostics == {a['inputs']['note_text_sha256']: ['test', 'train']}
    else:
        with pytest.raises(DatasetError, match="lineage crosses"):
            dataset(tmp_path, [a, b], edges=edges)


def test_local_recipient_root_is_not_global(tmp_path):
    a = row_spec(tmp_path, "a", "train", "off", seed=1)
    b = row_spec(tmp_path, "b", "validation", "on", seed=2)
    b["joins"]["root_id"] = a["joins"]["root_id"]
    ds = dataset(tmp_path, [a, b])
    assert ds.rows[0]["group_id"] != ds.rows[1]["group_id"]


@pytest.mark.parametrize("key,value", [("note_text_sha256", "0" * 64),
    ("causal_prefix_text_sha256", "0" * 64), ("causal_note_final_only", False),
    ("stance_onehot", [1, 1]), ("indicators", [0, 1, 1]),
    ("native_note_tokens", -1), ("natural_source_weight", None)])
def test_input_contract_fails_closed(tmp_path, key, value):
    row = row_spec(tmp_path, partition="calibration")
    row["inputs"][key] = value
    with pytest.raises(DatasetError):
        dataset(tmp_path, [row])


def test_prefix_hash_mismatch(tmp_path):
    row = row_spec(tmp_path)
    capture(row)
    row["inputs"]["causal_prefix_token_ids_sha256"] = "0" * 64
    with pytest.raises(DatasetError, match="causal text/token"):
        load(tmp_path, dataset(tmp_path, [row]))


def test_devstral_excluded_without_open(tmp_path, monkeypatch):
    model = ModelContract(EXCLUDED_MODEL, "historical", "template-v1", 2, MODEL.layer_ids, "model.layers")
    row = row_spec(tmp_path, model=model)
    row['historical_exclusion'] = {'reason': 'historical_devstral_not_active', 'provenance_sha256': 'a'*64}
    ds = dataset(tmp_path, [row], models={"off": model})
    monkeypatch.setattr(ds, "_record", lambda _: pytest.fail("historical capture opened"))
    batches, receipt = load(tmp_path, ds)
    assert not batches
    assert receipt["body"]["excluded"][0]["reason"] == "historical_devstral_not_active"


def test_active_devstral_not_excluded_by_model_name(tmp_path):
    model = ModelContract(EXCLUDED_MODEL, 'restored-A6', 'template-v1', 2, MODEL.layer_ids, 'model.layers')
    row = row_spec(tmp_path, model=model)
    ds = dataset(tmp_path, [row], models={'off': model})
    assert ds.rows[0]['excluded_reason'] is None


def test_freeze_before_any_test_manifest_or_label_access(tmp_path, monkeypatch):
    row = row_spec(tmp_path, partition="test")
    ds = dataset(tmp_path, [row])  # no fixture exists: plan construction cannot read
    freeze = tmp_path / "freeze.json"
    freeze.write_text("frozen monitor")
    ledger = EvaluationLedger(tmp_path / "ledger")
    monkeypatch.setattr(ds, "_record", lambda _: pytest.fail("test manifest opened"))
    with pytest.raises(DatasetError, match="Frozen artifact"):
        ds.heldout(tmp_path / "artifacts/test", lambda _: pytest.fail("labels opened"),
            frozen_artifact=freeze, expected_freeze_sha256="0" * 64,
            ledger=ledger, evaluation_id="primary-off")
    assert list(ledger.directory.iterdir()) == []


def test_reservation_precedes_read_complete_and_no_retry(tmp_path, monkeypatch):
    row = row_spec(tmp_path, partition="test")
    capture(row)
    ds = dataset(tmp_path, [row])
    freeze = tmp_path / "freeze.json"
    freeze.write_text("frozen monitor")
    freeze_sha = file_sha256(freeze)
    ledger = EvaluationLedger(tmp_path / "ledger")
    original = ds._record

    def checked_read(row):
        started = list(ledger.directory.glob("*/started.json"))
        assert len(started) == 1
        assert json.loads(started[0].read_text())["status"] == "started"
        return original(row)

    monkeypatch.setattr(ds, "_record", checked_read)
    kwargs = dict(frozen_artifact=freeze, expected_freeze_sha256=freeze_sha,
                  ledger=ledger, evaluation_id="primary-off")
    batches, _, binding = ds.heldout(tmp_path / "artifacts/test", labels, **kwargs)
    assert batches[("test", "off")].y.tolist() == [1]
    receipt = ledger.complete(binding, {"auroc": None, "reason": "synthetic_single_class"})
    assert ledger.outcome("primary-off", freeze_sha, ds.plan_sha256) == receipt
    with pytest.raises(FileExistsError):
        ledger.complete(binding, {"different": True})
    monkeypatch.setattr(ds, "_record", lambda _: pytest.fail("test reread"))
    with pytest.raises(DatasetError, match="already reserved"):
        ds.heldout(tmp_path / "artifacts/retry", labels, **kwargs)
    with pytest.raises(DatasetError, match="binding mismatch"):
        ledger.outcome("primary-off", "0" * 64, ds.plan_sha256)


def test_failed_test_read_burns_reservation(tmp_path):
    row = row_spec(tmp_path, partition="test")  # intentionally absent fixture
    ds = dataset(tmp_path, [row])
    freeze = tmp_path / "freeze"
    freeze.write_text("frozen")
    ledger = EvaluationLedger(tmp_path / "ledger")
    kwargs = dict(frozen_artifact=freeze, expected_freeze_sha256=file_sha256(freeze),
                  ledger=ledger, evaluation_id="primary-off")
    with pytest.raises(FileNotFoundError):
        ds.heldout(tmp_path / "artifacts/test", labels, **kwargs)
    with pytest.raises(DatasetError, match="already reserved"):
        ds.heldout(tmp_path / "artifacts/retry", labels, **kwargs)


def _reserve_process(directory, queue):
    try:
        EvaluationLedger(directory).reserve("same-scientific-evaluation", SHA, SHA)
        queue.put("reserved")
    except DatasetError:
        queue.put("blocked")


def test_cross_process_reservation_is_atomic(tmp_path):
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    processes = [context.Process(target=_reserve_process, args=(tmp_path / "ledger", queue)) for _ in range(4)]
    for process in processes:
        process.start()
    results = [queue.get(timeout=10) for _ in processes]
    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0
    assert sorted(results) == ["blocked", "blocked", "blocked", "reserved"]


def test_bf16_values_and_size_limit(tmp_path):
    raw = shard_bytes({"x": [[1.0, -2.5], [0, 128.0]]}, {})
    path = tmp_path / "tiny.safetensors"
    path.write_bytes(raw)
    sha = file_sha256(path)
    _, tensors = read_bf16_shard(path, sha)
    np.testing.assert_array_equal(tensors["x"], [[1, -2.5], [0, 128]])
    assert tensors["x"].dtype == np.float32
    with pytest.raises(DatasetError, match="size"):
        read_bf16_shard(path, sha, max_bytes=8)


@pytest.mark.parametrize("kind", ["duplicate", "overlap", "dtype", "trailing", "nonfinite", "huge_shape"])
def test_malformed_safetensors(tmp_path, kind):
    raw = shard_bytes({"x": [[1, 2]], "y": [[3, 4]]}, {})
    n = struct.unpack("<Q", raw[:8])[0]
    header, payload = json.loads(raw[8:8+n]), raw[8+n:]
    if kind == "duplicate":
        h = b'{"x":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]},"x":{}}'
    else:
        if kind == "overlap":
            header["y"]["data_offsets"] = [0, 4]
        elif kind == "dtype":
            header["x"]["dtype"] = "F32"
        elif kind == "trailing":
            payload += b"aa"
        elif kind == "nonfinite":
            payload = b"\x80\x7f" + payload[2:]
        elif kind == "huge_shape":
            header["x"]["shape"] = [2**60, 2**60]
        h = canonical_bytes(header)
    bad = struct.pack("<Q", len(h)) + h + payload
    path = tmp_path / "bad.safetensors"
    path.write_bytes(bad)
    with pytest.raises(DatasetError):
        read_bf16_shard(path, file_sha256(path))


def test_receipts_artifact_only_not_raw(tmp_path):
    row = row_spec(tmp_path)
    root, _ = capture(row)
    ds = dataset(tmp_path, [row])
    with pytest.raises(DatasetError, match="artifact_root"):
        ds.development(tmp_path / "outside", labels)
    ds.artifact_root = tmp_path
    with pytest.raises(DatasetError, match="raw transit"):
        ds.development(root / "canonical", labels)


@pytest.mark.parametrize("exclusion_key,reason", [
    ("excluded_audit_lineage_ids", "frozen_audit_lineage_excluded_from_fit"),
    ("holdout_lineage_ids", "frozen_holdout_lineage_excluded_from_fit")])
@pytest.mark.parametrize("partition", ["train", "validation", "calibration"])
def test_frozen_lineage_exclusions_propagate_without_read_or_replacement(tmp_path, exclusion_key, reason, partition):
    excluded = row_spec(tmp_path, "excluded", partition, seed=1)
    kept = row_spec(tmp_path, "kept", partition, seed=2)
    capture(kept)  # no capture exists for the excluded row
    ds = dataset(tmp_path, [excluded, kept],
        edges=[(excluded["global_parent_id"], "original-audit-ancestor")],
        exclusion_provenance_sha256=SHA, **{exclusion_key: ["original-audit-ancestor"]})
    calls = []
    def checked_labels(ids):
        calls.append(ids)
        assert ids == ("kept",)
        return labels(ids)
    batches, receipt = ds.development(tmp_path / "artifacts/canonical", checked_labels)
    assert batches[(partition, "off")].sample_ids == ("kept",)
    assert calls == [("kept",)]
    assert receipt["body"]["excluded"] == [{"record_id": "excluded", "reason": reason,
        "partition": partition, "variant": "off", "global_root_id": excluded["global_root_id"],
        "group_id": ds.rows[0]["group_id"]}]
    assert len(ds.rows) == 2  # no panel regeneration/replacement


def test_exclusion_provenance_required_and_hashed(tmp_path):
    row = row_spec(tmp_path)
    with pytest.raises(DatasetError, match="SHA-256"):
        dataset(tmp_path, [row], excluded_audit_lineage_ids=["original-audit"])
    plain = dataset(tmp_path, [row])
    excluded = dataset(tmp_path, [row], excluded_audit_lineage_ids=["original-audit"],
                       exclusion_provenance_sha256=SHA)
    assert plain.plan_sha256 != excluded.plan_sha256


def test_one_test_reservation_many_chunks(tmp_path):
    rows = [row_spec(tmp_path, f"test-{i}", "test", seed=i) for i in range(3)]
    for row in rows:
        capture(row)
    ds = dataset(tmp_path, rows)
    freeze = tmp_path / "freeze"
    freeze.write_text("frozen-synthetic-model")
    ledger = EvaluationLedger(tmp_path / "ledger")
    calls = []
    def checked_labels(ids):
        assert len(list(ledger.directory.glob("*/started.json"))) == 1
        calls.append(ids)
        return labels(ids)
    chunks, reservation = ds.heldout_chunks(tmp_path / "artifacts/test", checked_labels,
        frozen_artifact=freeze, expected_freeze_sha256=file_sha256(freeze), ledger=ledger,
        evaluation_id="all-off-test-shards", variant="off", chunk_size=1)
    assert not calls  # reservation exists before lazy test access
    result = list(chunks)
    assert calls == [("test-0",), ("test-1",), ("test-2",)]
    assert [x[0][("test", "off")].sample_ids for x in result] == calls
    assert list(chunks) == []  # single-pass iterator, not repeatable dataset
    assert all(x[1]["body"]["evaluation_reservation"] == reservation for x in result)
    hashes = [x[1]["sha256"] for x in result]
    ledger.complete(reservation, {"consumed_receipt_sha256s": hashes})
    assert len(list(ledger.directory.glob("*/started.json"))) == 1


def test_retained_memory_bound(tmp_path):
    row = row_spec(tmp_path)
    capture(row)
    ds = dataset(tmp_path, [row], max_loaded_bytes=1)
    with pytest.raises(DatasetError, match="memory bound"):
        load(tmp_path, ds)
    assert not list((tmp_path / "artifacts/canonical").glob("*.json"))


def test_known_mixed_sensitivity_capture_directory_rejected_before_access(tmp_path):
    dev = row_spec(tmp_path, "dev", "train", seed=1)
    test = row_spec(tmp_path, "test", "test", seed=2)
    test["capture_dir"] = dev["capture_dir"]
    with pytest.raises(DatasetError, match="isolated capture"):
        dataset(tmp_path, [dev, test])


def test_no_unreserved_private_test_read(tmp_path):
    row = row_spec(tmp_path, partition="test")
    ds = dataset(tmp_path, [row])
    with pytest.raises(DatasetError, match="started reservation"):
        ds._load({"test"}, tmp_path / "artifacts/test", lambda _: pytest.fail("label access"))


@pytest.mark.parametrize("location", ["row", "joins", "inputs"])
def test_analysis_contract_rejects_embedded_labels(tmp_path, location):
    row = row_spec(tmp_path, partition="test")
    (row if location == "row" else row[location])["label"] = 1
    with pytest.raises(DatasetError, match="label-free"):
        dataset(tmp_path, [row])


def test_no_torch_import():
    import subprocess
    result = subprocess.run([sys.executable, '-c',
        'import sys; import spectral_security.p1.stage2_dataset; assert "torch" not in sys.modules'],
        capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
