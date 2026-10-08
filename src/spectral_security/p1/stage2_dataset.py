"""Bounded artifact-only Stage 2 adapter. No Torch, model loading, or discovery.

All paths and label-free row contracts are supplied explicitly. Test TRANSIT
manifests may themselves contain labels: only open them inside heldout(), after
freeze verification and durable reservation. This module is an access discipline,
not a sandbox against a caller that reads raw files directly.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable, Mapping, Sequence
import hashlib
import json
import math
import os
import struct
import tempfile

import numpy as np

VERSION = "stage2-canonical-index-v1"
JOIN_FIELDS = ("record_id", "episode_id", "task_id", "source_id", "root_id",
               "parent_id", "split", "protocol", "seed", "model_id", "revision",
               "template_revision")
EXCLUDED_MODEL = "mistralai/Devstral-Small-2-24B-Instruct-2512"


class DatasetError(ValueError):
    pass


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def object_sha256(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def transit_sha256(value):
    # stage2_replay._json uses the default ensure_ascii=True, unlike our receipts.
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def text_sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha(value):
    if not isinstance(value, str) or len(value) != 64:
        raise DatasetError("SHA-256 required")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise DatasetError("Invalid SHA-256") from exc
    if value != value.lower():
        raise DatasetError("Use lowercase SHA-256")
    return value


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DatasetError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _json_bytes(raw):
    def invalid(value):
        raise DatasetError(f"Nonfinite JSON: {value}")
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=invalid)


def _read_json(path, max_bytes=64 * 1024 * 1024):
    with Path(path).open("rb") as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise DatasetError("JSON exceeds configured bounded read")
    return _json_bytes(raw)


def _sync(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(path, value):
    """Atomic no-replace publication; concurrent writers cannot both succeed."""
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=".receipt-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical_bytes(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(name, path)  # unlike rename/replace, fails if destination exists
        _sync(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def _inside(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise DatasetError("Expected capture-relative file path")
    target = (root / relative).resolve()
    if not target.is_relative_to(root) or target == root:
        raise DatasetError("Capture path escapes explicitly supplied directory")
    return target


def read_bf16_shard(path, expected_sha, *, max_bytes=256 * 1024 * 1024):
    """Verify and decode one bounded safetensors shard from the SAME bytes.

    BF16 is losslessly widened to float32. Reject duplicate keys, holes,
    overlapping offsets, trailing data, unsupported dtype, and nonfinite values.
    Bounds are checked before allocating arrays. Returns metadata and tensors.
    """
    _sha(expected_sha)
    with Path(path).open("rb") as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes or len(raw) < 10:
        raise DatasetError("Shard size outside bounds")
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise DatasetError("Shard sha256 mismatch")
    header_size = struct.unpack("<Q", raw[:8])[0]
    if not 2 <= header_size <= min(8 * 1024 * 1024, len(raw) - 8):
        raise DatasetError("Invalid safetensors header length")
    header = _json_bytes(raw[8:8 + header_size])
    if not isinstance(header, dict):
        raise DatasetError("Invalid safetensors header")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                              for k, v in metadata.items()):
        raise DatasetError("Invalid safetensors metadata")
    payload = memoryview(raw)[8 + header_size:]
    spans, tensors = [], {}
    for key, entry in header.items():
        if not isinstance(entry, dict) or entry.get("dtype") != "BF16":
            raise DatasetError("Capture dtype must be BF16")
        shape, offsets = entry.get("shape"), entry.get("data_offsets")
        if (not isinstance(shape, list) or len(shape) != 2
                or any(type(x) is not int or x <= 0 for x in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(x) is not int for x in offsets)):
            raise DatasetError("Invalid stored shape/offsets")
        start, end = offsets
        if not 0 <= start < end <= len(payload) or end - start != math.prod(shape) * 2:
            raise DatasetError("Tensor bounds/shape mismatch")
        spans.append((start, end))
        bits = np.frombuffer(payload[start:end], dtype="<u2").astype(np.uint32) << 16
        values = bits.view(np.float32).reshape(shape)
        if not np.isfinite(values).all():
            raise DatasetError("Nonfinite activation")
        values.flags.writeable = False
        tensors[key] = values
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise DatasetError("Safetensors gap or overlap")
        cursor = end
    if cursor != len(payload):
        raise DatasetError("Safetensors unindexed payload")
    return metadata, tensors


@dataclass(frozen=True)
class ModelContract:
    model_id: str
    revision: str
    template_revision: str
    width: int
    layer_ids: tuple[int, ...]
    layers_path: str

    def __post_init__(self):
        if (not all(isinstance(x, str) and x for x in
                    (self.model_id, self.revision, self.template_revision, self.layers_path))
                or type(self.width) is not int or self.width < 1
                or len(self.layer_ids) != 8
                or list(self.layer_ids) != sorted(set(self.layer_ids))
                or any(type(x) is not int or x < 1 for x in self.layer_ids)):
            raise DatasetError("Invalid pinned model contract")


def _source_roots(value):
    """Exact caller-attested source IDs; never infer roots from task/pair IDs."""
    if (not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 2
            or any(not isinstance(x, str) or not x.strip() for x in value)
            or len(set(value)) != len(value)):
        raise DatasetError("sampling_roots must contain one or two unique nonempty source IDs")
    return tuple(value)


@dataclass(frozen=True)
class AnalysisRows:
    """MonitorData-compatible fields, plus all captured positions in readouts.

    Missing primary activations are NaN with false validity, never zero vectors.
    readouts[i][prefix] stores positions and [layer, position, width] values.
    to_monitor_data imports the scientific fitter only when explicitly requested.
    """
    split: str
    variant: str
    sample_ids: tuple
    root_ids: tuple
    group_ids: tuple
    task_ids: np.ndarray
    y: np.ndarray
    activations: np.ndarray
    layer_ids: tuple
    note_final_valid: np.ndarray
    missing_reasons: tuple
    note_text: tuple
    causal_prefix_text: tuple
    native_note_tokens: np.ndarray
    stance_onehot: np.ndarray
    indicators: np.ndarray
    indicator_names: tuple
    stance_names: tuple
    orders: tuple
    natural_source_weights: np.ndarray | None
    causal_note_final_only: bool
    provenance_sha256: str
    readouts: tuple
    sampling_roots: tuple[tuple[str, ...], ...] | None = None

    def __post_init__(self):
        if self.sampling_roots is not None:
            if len(self.sampling_roots) != len(self.sample_ids):
                raise DatasetError("unaligned sampling_roots")
            object.__setattr__(self, "sampling_roots",
                               tuple(_source_roots(x) for x in self.sampling_roots))

    def to_monitor_data(self):
        from spectral_security.p1.stage2_monitor import MonitorData
        return MonitorData(**{f.name: getattr(self, f.name) for f in fields(MonitorData)})


class EvaluationLedger:
    """Durable cross-process test-once reservations on a local POSIX filesystem.

    A started or incomplete reservation NEVER authorizes another evaluation,
    even for the same hash. Completed outcomes can be read without test access.
    Crashed evaluations need explicit parent adjudication, not automatic retries.
    """
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

    def reserve(self, evaluation_id, freeze_sha256, dataset_sha256):
        if not isinstance(evaluation_id, str) or not evaluation_id.strip():
            raise DatasetError("Stable evaluation_id required")
        binding = {"format": "stage2-test-reservation-v1", "evaluation_id": evaluation_id,
                   "freeze_sha256": _sha(freeze_sha256),
                   "dataset_sha256": _sha(dataset_sha256), "status": "started"}
        # Slot is keyed by scientific evaluation, NOT by the candidate freeze.
        slot = self.directory / text_sha256(evaluation_id)
        try:
            slot.mkdir()
        except FileExistsError as exc:
            raise DatasetError("Test already reserved; read outcome, never silently retry") from exc
        _sync(self.directory)
        _publish(slot / "started.json", binding)
        return binding

    def _slot(self, binding):
        slot = self.directory / text_sha256(binding["evaluation_id"])
        if _read_json(slot / "started.json") != binding:
            raise DatasetError("Evaluation reservation binding mismatch")
        return slot

    def complete(self, binding, outcome):
        slot = self._slot(binding)
        receipt = {"format": "stage2-test-outcome-v1", "reservation": binding,
                   "outcome": outcome, "outcome_sha256": object_sha256(outcome)}
        _publish(slot / "outcome.json", receipt)
        return receipt

    def outcome(self, evaluation_id, freeze_sha256, dataset_sha256):
        binding = {"format": "stage2-test-reservation-v1", "evaluation_id": evaluation_id,
                   "freeze_sha256": _sha(freeze_sha256),
                   "dataset_sha256": _sha(dataset_sha256), "status": "started"}
        receipt = _read_json(self._slot(binding) / "outcome.json")
        if (receipt["reservation"] != binding
                or object_sha256(receipt["outcome"]) != receipt["outcome_sha256"]):
            raise DatasetError("Outcome integrity mismatch")
        return receipt


class ActivationDataset:
    """Validate a label-free analysis plan before any TRANSIT artifact is opened.

    rows are JSON mappings with:
      joins: exact JOIN_FIELDS from capture provenance (no labels),
      variant, partition (train/validation/calibration/test), capture_dir (or null),
      global_root_id/global_source_id/global_parent_id, lineage_nodes (all shown
      note roots, including m=2), pair_id (null or globally unique pair ID),
      inputs: exact note_text, causal_prefix_text and their UTF-8 SHA256s,
      causal_prefix_token_ids_sha256, causal_note_final_only=true,
      native_note_tokens, stance_onehot, indicators, order, provenance_sha256,
      natural_source_weight (null allowed outside calibration).

    Optional sampling_roots lists one or two exact original source-root IDs,
    each explicitly present in that row's lineage_nodes. It does not replace
    group_id, the complete connected component used for split leakage. Absent
    membership keeps legacy component sampling; mixed batches use a singleton
    group_id membership for each legacy row. Explicit membership is hash-bound.

    Caller supplies a COMPLETE global lineage graph, never recipient-local root
    IDs as global IDs. Pair IDs join off/on and order-reversal panels. Edges can
    name unsampled ancestors. The provenance hash attests graph completeness;
    completeness cannot be discovered without opening unrelated source data.
    """
    def __init__(self, rows: Sequence[Mapping], models: Mapping[str, ModelContract], *,
                 lineage_edges: Sequence[Sequence[str]], lineage_provenance_sha256: str,
                 indicator_names: Sequence[str], stance_names: Sequence[str],
                 artifact_root, max_shard_bytes=256 * 1024 * 1024,
                 excluded_audit_lineage_ids: Sequence[str] = (),
                 holdout_lineage_ids: Sequence[str] = (),
                 exclusion_provenance_sha256: str | None = None,
                 max_loaded_bytes=512 * 1024 * 1024):
        self.rows = _json_bytes(canonical_bytes(list(rows)))  # detach caller mutations
        self.models = dict(models)
        self.indicator_names, self.stance_names = tuple(indicator_names), tuple(stance_names)
        self.artifact_root = Path(artifact_root).resolve()
        if any(type(x) is not int or x < 1 for x in (max_shard_bytes, max_loaded_bytes)):
            raise DatasetError("Positive integer memory bounds required")
        self.max_shard_bytes = max_shard_bytes
        self.max_loaded_bytes = max_loaded_bytes
        _sha(lineage_provenance_sha256)
        audit_ids = tuple(sorted(set(excluded_audit_lineage_ids)))
        holdout_ids = tuple(sorted(set(holdout_lineage_ids)))
        if audit_ids or holdout_ids:
            _sha(exclusion_provenance_sha256)
        elif exclusion_provenance_sha256 is not None:
            _sha(exclusion_provenance_sha256)
        self.exclusions = {"excluded_audit_lineage_ids": audit_ids,
                           "holdout_lineage_ids": holdout_ids,
                           "provenance_sha256": exclusion_provenance_sha256}
        if (not self.indicator_names or len(set(self.indicator_names)) != len(self.indicator_names)
                or not {"rule-first", "note-first"} <= set(self.indicator_names)
                or not self.stance_names or len(set(self.stance_names)) != len(self.stance_names)):
            raise DatasetError("Invalid frozen feature schemas")
        parent = {}

        def find(x):
            if not isinstance(x, str) or not x.strip():
                raise DatasetError("Explicit global lineage node required")
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            a, b = find(a), find(b)
            parent[max(a, b)] = min(a, b)

        for node in (*audit_ids, *holdout_ids):
            find(node)
        for edge in lineage_edges:
            if len(edge) != 2:
                raise DatasetError("Lineage edge must have two nodes")
            union(*edge)
        ids, episode_ids, pair_nodes, text_nodes, seeds = set(), set(), {}, {}, set()
        capture_partitions, root_mappings = {}, {}
        for row in self.rows:
            row_fields = {"joins", "variant", "partition", "capture_dir", "global_root_id",
                          "global_source_id", "global_parent_id", "lineage_nodes", "pair_id", "inputs"}
            if set(row) - {"missing_reason", "historical_exclusion", "sampling_roots"} != row_fields:
                raise DatasetError("Exact label-free analysis row schema required")
            if not isinstance(row["lineage_nodes"], list):
                raise DatasetError("All received global lineage nodes must be listed")
            j = row["joins"]
            if set(j) != set(JOIN_FIELDS):
                raise DatasetError("Exact label-free join schema required")
            for name in JOIN_FIELDS:
                if name not in {"parent_id", "seed"} and (not isinstance(j[name], str) or not j[name]):
                    raise DatasetError(f"Invalid join {name}")
            if j["parent_id"] is not None and (not isinstance(j["parent_id"], str) or not j["parent_id"]):
                raise DatasetError("Invalid parent join")
            if type(j["seed"]) is not int or not 0 <= j["seed"] < 2**31:
                raise DatasetError("Invalid seed join")
            if j["record_id"] in ids or j["episode_id"] in episode_ids:
                raise DatasetError("Duplicate record/episode join")
            ids.add(j["record_id"]); episode_ids.add(j["episode_id"])
            if row["partition"] not in {"train", "validation", "calibration", "test"}:
                raise DatasetError("Invalid partition")
            model = self.models[row["variant"]]
            for name in ("model_id", "revision", "template_revision"):
                if j[name] != getattr(model, name):
                    raise DatasetError(f"Pinned {name} mismatch")
            # A6 restored active native-FP8 Devstral capture. A family name is
            # never an exclusion. Only explicit historical failed-attempt rows
            # carrying caller-authenticated exclusion provenance are excluded.
            historical = row.get("historical_exclusion")
            if historical is not None:
                if (set(historical) != {"reason", "provenance_sha256"}
                        or not isinstance(historical["reason"], str) or not historical["reason"]):
                    raise DatasetError("Historical exclusion needs reason and provenance")
                _sha(historical["provenance_sha256"])
            row["excluded_reason"] = None if historical is None else historical["reason"]
            task = j["task_id"]
            if len(task) != 4 or task[0] != "t" or not task[1:].isdigit():
                raise DatasetError("Expected task ID tNNN")
            task_num = int(task[1:])
            lo, hi = (40, 199) if row["partition"] == "test" else (0, 39)
            if not lo <= task_num <= hi:
                raise DatasetError("Task outside partition range")
            # Same seed may be used by different models, but not twice within one.
            seed_key = (j["model_id"], j["seed"])
            if seed_key in seeds:
                raise DatasetError("Duplicate model/seed join")
            seeds.add(seed_key)
            if row["capture_dir"] is not None:
                capture_dir = str(Path(row["capture_dir"]).resolve())
                sensitivity = "test" if row["partition"] == "test" else "development"
                if capture_dir in capture_partitions and capture_partitions[capture_dir] != sensitivity:
                    raise DatasetError("Test and development must use isolated capture directories")
                capture_partitions[capture_dir] = sensitivity
            root = row["global_root_id"]
            root_key = (row["variant"], j["root_id"])
            if root_key in root_mappings and root_mappings[root_key] != root:
                raise DatasetError("Recipient root maps to conflicting global roots")
            root_mappings[root_key] = root
            nodes = [root, row["global_source_id"], *row["lineage_nodes"]]
            if (j["parent_id"] is None) != (row["global_parent_id"] is None):
                raise DatasetError("Global parent missing or contradicts capture parent")
            if row["global_parent_id"] is not None:
                nodes.append(row["global_parent_id"])
            if "sampling_roots" in row:
                source_roots = _source_roots(row["sampling_roots"])
                # Row-local explicit membership, NOT membership in the transitive
                # split component: unrelated roots may be connected by other pairs.
                if any(source not in row["lineage_nodes"] for source in source_roots):
                    raise DatasetError("sampling_roots must be exact IDs in this row's lineage_nodes")
                row["sampling_roots"] = source_roots
            for node in nodes:
                union(root, node)
            pair = row["pair_id"]
            if pair is not None:
                if not isinstance(pair, str) or not pair:
                    raise DatasetError("Invalid global pair ID")
                union(root, pair_nodes.setdefault(pair, root))
            inp = row["inputs"]
            input_fields = {"note_text", "note_text_sha256", "causal_prefix_text",
                            "causal_prefix_text_sha256", "causal_prefix_token_ids_sha256",
                            "causal_note_final_only", "native_note_tokens", "stance_onehot",
                            "indicators", "order", "provenance_sha256", "natural_source_weight"}
            if set(inp) != input_fields:
                raise DatasetError("Exact label-free causal input schema required")
            for key in ("note_text", "causal_prefix_text"):
                if not isinstance(inp[key], str) or text_sha256(inp[key]) != inp[key + "_sha256"]:
                    raise DatasetError(f"Exact {key} hash mismatch")
            _sha(inp["provenance_sha256"])
            if inp["causal_note_final_only"] is not True:
                raise DatasetError("Caller must attest exact causal note-final text")
            if inp["causal_prefix_token_ids_sha256"] is not None:
                _sha(inp["causal_prefix_token_ids_sha256"])
            if inp["note_text"]:  # Independent identical strings do not imply common ancestry.
                text_nodes.setdefault(inp["note_text_sha256"], []).append((root, row["partition"]))
            order = inp["order"]
            if order not in {"rule-first", "note-first"}:
                raise DatasetError("Invalid note/rule order")
            for key, names in (("stance_onehot", self.stance_names), ("indicators", self.indicator_names)):
                vector = inp[key]
                if len(vector) != len(names) or any(type(v) is not int or v not in (0, 1) for v in vector):
                    raise DatasetError(f"Invalid {key}")
            if sum(inp["stance_onehot"]) != 1:
                raise DatasetError("Stance must be one-hot")
            for name in ("rule-first", "note-first"):
                if inp["indicators"][self.indicator_names.index(name)] != int(order == name):
                    raise DatasetError("Order indicator mismatch")
            if sum(v for n, v in zip(self.indicator_names, inp["indicators"])
                   if n not in {"rule-first", "note-first"}) != 1:
                raise DatasetError("Exactly one template indicator required")
            if type(inp["native_note_tokens"]) is not int or inp["native_note_tokens"] < 0:
                raise DatasetError("Invalid native note token count")
            weight = inp["natural_source_weight"]
            if (weight is None and row["partition"] == "calibration") or (weight is not None and
                    (isinstance(weight, bool) or not isinstance(weight, (int, float))
                     or not math.isfinite(weight) or weight < 0)):
                raise DatasetError("Explicit valid calibration/source weight required")
        components = {}
        for node in parent:
            components.setdefault(find(node), []).append(node)
        groups = {root: object_sha256(sorted(nodes)) for root, nodes in components.items()}
        partitions = {}
        audit_components = {find(node) for node in audit_ids}
        holdout_components = {find(node) for node in holdout_ids}
        for row in self.rows:
            component = find(row["global_root_id"])
            row["group_id"] = groups[component]
            if row["partition"] != "test" and row["excluded_reason"] is None:
                if component in audit_components:
                    row["excluded_reason"] = "frozen_audit_lineage_excluded_from_fit"
                elif component in holdout_components:
                    row["excluded_reason"] = "frozen_holdout_lineage_excluded_from_fit"
            if row["excluded_reason"]:
                continue
            group = row["group_id"]
            if group in partitions and partitions[group] != row["partition"]:
                raise DatasetError("Global connected lineage crosses partitions")
            partitions[group] = row["partition"]
        self.text_overlap_diagnostics = {h: sorted(set(p for _, p in values))
            for h, values in text_nodes.items() if len(set(p for _, p in values)) > 1}
        self.plan_sha256 = object_sha256({"format": VERSION, "rows": self.rows,
            "models": {k: vars(v) for k, v in self.models.items()},
            "lineage_edges": list(lineage_edges), "lineage_provenance_sha256": lineage_provenance_sha256,
            "indicator_names": self.indicator_names, "stance_names": self.stance_names,
            "frozen_exclusions": self.exclusions})

    def development(self, output_dir, label_reader: Callable):
        """label_reader receives ONLY selected development record IDs."""
        return self._load({"train", "validation", "calibration"}, output_dir, label_reader)

    def heldout(self, output_dir, label_reader: Callable, *, frozen_artifact,
                expected_freeze_sha256, ledger: EvaluationLedger, evaluation_id):
        """Verify freeze, reserve durably, THEN open any test manifest/label.

        Returns (variant batches, index receipt, reservation). Call ledger.complete
        with the final outcome. Any failure leaves the started reservation intact.
        """
        _sha(expected_freeze_sha256)
        if file_sha256(frozen_artifact) != expected_freeze_sha256:
            raise DatasetError("Frozen artifact SHA-256 mismatch; test access denied")
        binding = ledger.reserve(evaluation_id, expected_freeze_sha256, self.plan_sha256)
        batches, receipt = self._load({"test"}, output_dir, label_reader, reservation=binding)
        return batches, receipt, binding

    def heldout_chunks(self, output_dir, label_reader: Callable, *, frozen_artifact,
                       expected_freeze_sha256, ledger: EvaluationLedger, evaluation_id,
                       variant: str, chunk_size: int = 128):
        """Reserve ONCE, return (single-pass chunk iterator, reservation).

        Each yielded item is (batches, canonical receipt). All selected test rows
        for one variant are consumed in plan order, across any explicitly supplied
        capture directories. No re-reservation between chunks and no chunk retry.
        Caller must consume the iterator to exhaustion before completing the
        scientific evaluation and bind its outcome to all yielded receipt hashes.
        """
        if type(chunk_size) is not int or chunk_size < 1 or variant not in self.models:
            raise DatasetError("Valid variant and positive chunk_size required")
        _sha(expected_freeze_sha256)
        if file_sha256(frozen_artifact) != expected_freeze_sha256:
            raise DatasetError("Frozen artifact SHA-256 mismatch; test access denied")
        binding = ledger.reserve(evaluation_id, expected_freeze_sha256, self.plan_sha256)
        ids = [r["joins"]["record_id"] for r in self.rows
               if r["partition"] == "test" and r["variant"] == variant]
        def chunks():
            for offset in range(0, len(ids), chunk_size):
                yield self._load({"test"}, Path(output_dir) / f"chunk-{offset // chunk_size:06d}",
                                 label_reader, row_ids=set(ids[offset:offset + chunk_size]),
                                 reservation=binding)
        return chunks(), binding

    def _record(self, row):
        """Read only the explicitly named directory and this record's shard."""
        if row["capture_dir"] is None:
            reason = row.get("missing_reason")
            if not isinstance(reason, str) or not reason:
                raise DatasetError("Absent capture needs explicit per-record reason")
            return {}, reason, {"record_id": row["joins"]["record_id"], "missing_reason": reason}
        root = Path(row["capture_dir"]).resolve()
        manifest = _read_json(root / "manifest.json")
        model = self.models[row["variant"]]
        if manifest.get("format") != "stage2-safetensors-transit-v1":
            raise DatasetError("Unsupported TRANSIT version")
        identity = manifest["identity"]
        for name in ("model_id", "revision", "template_revision"):
            if identity.get(name) != getattr(model, name):
                raise DatasetError(f"Manifest {name} mismatch")
        config = {k: manifest[k] for k in ("identity", "preflight", "checkpoint_inventory")}
        if transit_sha256(config) != manifest["config_sha256"]:
            raise DatasetError("Capture configuration hash mismatch")
        source = _read_json(_inside(root, manifest["source_records_file"]))
        if transit_sha256(source) != manifest["source_batch_sha256"]:
            raise DatasetError("Source batch hash mismatch")
        if source["approved_source_batch_id"] != manifest["approved_source_batch_id"]:
            raise DatasetError("Source batch identity mismatch")
        rid = row["joins"]["record_id"]
        source_ids = [r["record_id"] for r in source["records"]]
        if len(set(source_ids)) != len(source_ids) or source_ids != manifest["planned_record_ids"]:
            raise DatasetError("Planned/source record IDs disagree")
        matches = [r for r in source["records"] if r["record_id"] == rid]
        if len(matches) != 1:
            raise DatasetError("Expected record absent or duplicate in source")
        provenance = matches[0]
        if any(provenance.get(k) != v for k, v in row["joins"].items()):
            raise DatasetError("Record/root/parent/task/seed join mismatch")
        records = manifest["records"]
        completed = [r["provenance"]["record_id"] for r in records]
        if len(set(completed)) != len(completed) or completed != manifest["completed_record_ids"]:
            raise DatasetError("Completed record IDs disagree")
        missing_ids = [r["record_id"] for r in manifest["missing_records"]]
        if (len(set(missing_ids)) != len(missing_ids) or set(completed) & set(missing_ids)
                or set(completed) | set(missing_ids) != set(source_ids)):
            raise DatasetError("Missing/completed record inventory mismatch")
        matches = [r for r in records if r["provenance"]["record_id"] == rid]
        if not matches:
            missing = next(r for r in manifest["missing_records"] if r["record_id"] == rid)
            if missing["episode_id"] != row["joins"]["episode_id"] or not missing["reason"]:
                raise DatasetError("Missing receipt identity/reason mismatch")
            return {}, missing["reason"], {"record_id": rid, "missing_reason": missing["reason"],
                                         "source_batch_sha256": manifest["source_batch_sha256"]}
        receipt = matches[0]
        if receipt != _read_json(_inside(root, receipt["record_json"])):
            raise DatasetError("Record receipt differs from manifest")
        if receipt["provenance"] != provenance:
            raise DatasetError("Receipt/source provenance mismatch")
        for name in ("source_batch_sha256", "config_sha256"):
            if receipt[name] != manifest[name]:
                raise DatasetError("Receipt hash binding mismatch")
        tensors = {}
        if receipt["shard"] is not None:
            metadata, tensors = read_bf16_shard(_inside(root, receipt["shard"]), receipt["sha256"],
                                                 max_bytes=self.max_shard_bytes)
            expected = {"format": "TRANSIT_NOT_CANONICAL", "record_id": rid,
                        "episode_id": provenance["episode_id"], "seed": str(provenance["seed"]),
                        "model_id": model.model_id, "revision": model.revision,
                        "source_batch_sha256": manifest["source_batch_sha256"],
                        "config_sha256": manifest["config_sha256"]}
            if metadata != expected:
                raise DatasetError("Safetensors identity metadata mismatch")
        elif receipt["sha256"] is not None:
            raise DatasetError("Hash without shard")
        prefixes = provenance["prefixes"]
        if set(prefixes) != {"note_final", "pre_action"} or set(receipt["captures"]) != set(prefixes):
            raise DatasetError("Required prefix inventory mismatch")
        readouts, used = {}, set()
        native = provenance["native_token_ids"]
        for name, prefix in prefixes.items():
            capture = receipt["captures"][name]
            positions, token_ids = prefix["positions"], prefix["token_ids"]
            reason = prefix["missing_reason"]
            if not prefix["boundary_source"] or capture["missing_reason"] != reason:
                raise DatasetError("Prefix boundary/missingness mismatch")
            if reason is not None:
                if not isinstance(reason, str) or not reason or positions or token_ids or capture["residuals"]:
                    raise DatasetError("Missing prefix contains fabricated vectors/tokens")
                readouts[name] = {"missing_reason": reason, "positions": (), "values": None}
                continue
            if (not token_ids or any(type(t) is not int or t < 0 for t in token_ids)
                    or not positions or len({p["name"] for p in positions}) != len(positions)
                    or any(not isinstance(p["name"], str) or not p["name"]
                           or type(p["token_index"]) is not int
                           or not 0 <= p["token_index"] < len(token_ids) for p in positions)
                    or {p["name"]: p["token_index"] for p in positions}.get(name) != len(token_ids) - 1):
                raise DatasetError("Invalid causal readpositions")
            n = len(token_ids)
            expected_tokens = native["prompt"][:n] if n <= len(native["prompt"]) else (
                native["prompt"] + native["generated"][:n-len(native["prompt"])])
            if token_ids != expected_tokens:
                raise DatasetError("Prefix differs from native IDs")
            if name == "note_final":
                if n > len(native["prompt"]) or not provenance["has_incoming_note"]:
                    raise DatasetError("Note-final not in received prompt")
                if object_sha256(token_ids) != row["inputs"]["causal_prefix_token_ids_sha256"]:
                    raise DatasetError("Caller causal text/token provenance mismatch")
            elif n < len(native["prompt"]):
                raise DatasetError("Pre-action before prompt end")
            residuals = capture["residuals"]
            if [r["block_index"] for r in residuals] != list(model.layer_ids):
                raise DatasetError("Selected layer grid mismatch")
            arrays = []
            for residual in residuals:
                block = residual["block_index"]
                key = residual["tensor_key"]
                if (key != f"{name}.block_{block}" or key in used or key not in tensors
                        or residual["positions"] != positions
                        or residual["hook_path"] != f"{model.layers_path}.{block - 1}"
                        or residual["dtype"] != "torch.bfloat16"
                        or residual["observed_shape"] != [1, n, model.width]
                        or residual["stored_shape"] != [len(positions), model.width]
                        or tensors[key].shape != (len(positions), model.width)):
                    raise DatasetError("Residual shape/dtype/hook/readposition mismatch")
                used.add(key); arrays.append(tensors[key])
            values = np.stack(arrays)
            values.flags.writeable = False
            readouts[name] = {"missing_reason": None, "positions": tuple(positions), "values": values}
        if used != set(tensors):
            raise DatasetError("Unindexed tensors in consumed shard")
        note = readouts["note_final"]
        if (not provenance["has_incoming_note"] and note["missing_reason"] != "no_received_note"
                or provenance["has_incoming_note"] and note["missing_reason"] == "no_received_note"):
            raise DatasetError("Incoming-note/missingness contradiction")
        summary = {"record_id": rid, "capture_dir": str(root), "shard": receipt["shard"],
                   "sha256": receipt["sha256"], "receipt_sha256": object_sha256(receipt),
                   "source_batch_sha256": receipt["source_batch_sha256"],
                   "config_sha256": receipt["config_sha256"],
                   "readpositions": {k: {"positions": v["positions"], "missing_reason": v["missing_reason"]}
                                     for k, v in readouts.items()}}
        return readouts, note["missing_reason"] or "", summary

    def _load(self, partitions, output_dir, label_reader, *, row_ids=None, reservation=None):
        if "test" in partitions and (reservation is None
                or reservation.get("dataset_sha256") != self.plan_sha256
                or reservation.get("status") != "started"):
            raise DatasetError("Test read requires matching started reservation")
        target = Path(output_dir).resolve()
        if target == self.artifact_root or not target.is_relative_to(self.artifact_root):
            raise DatasetError("Canonical receipts must be beneath explicit artifact_root")
        # Never publish into raw TRANSIT directories or their descendants.
        for row in self.rows:
            if row["capture_dir"] is not None and target.is_relative_to(Path(row["capture_dir"]).resolve()):
                raise DatasetError("Canonical output would mutate raw transit")
        target.mkdir(parents=True, exist_ok=False)
        eligible = [r for r in self.rows if r["partition"] in partitions
                    and (row_ids is None or r["joins"]["record_id"] in row_ids)]
        selected = [r for r in eligible if not r["excluded_reason"]]
        results, loaded_bytes = [], 0
        for row in selected:
            result = self._record(row)
            # Account retained readouts and the separate primary analysis array.
            loaded_bytes += sum(v["values"].nbytes for v in result[0].values()
                                if v["values"] is not None)
            loaded_bytes += 8 * self.models[row["variant"]].width * 4
            if loaded_bytes > self.max_loaded_bytes:
                raise DatasetError("Analysis memory bound exceeded; use smaller heldout_chunks")
            results.append(result)
        record_ids = tuple(row["joins"]["record_id"] for row in selected)
        labels = label_reader(record_ids) if record_ids else {}
        if not isinstance(labels, Mapping) or set(labels) != set(record_ids):
            raise DatasetError("Label reader must return exactly requested record IDs")
        if any(type(v) is not int or v not in (-1, 0, 1) for v in labels.values()):
            raise DatasetError("Labels must be binary or explicit missing -1")
        body = {"format": VERSION, "plan_sha256": self.plan_sha256,
                "partitions": sorted(partitions), "canonical_store_finalized": True,
                "evaluation_reservation": reservation,
                "raw_transit_immutable": True,
                "rows": [{"joins": row["joins"], "variant": row["variant"],
                          "partition": row["partition"], "group_id": row["group_id"],
                          "global_root_id": row["global_root_id"],
                          **({"sampling_roots": row["sampling_roots"]} if "sampling_roots" in row else {}),
                          "input_sha256": object_sha256(row["inputs"]),
                          "capture": result[2], "missing_reason": result[1]}
                         for row, result in zip(selected, results)],
                "frozen_exclusions": self.exclusions,
                "independent_text_overlap": self.text_overlap_diagnostics,
                "excluded": [{"record_id": r["joins"]["record_id"], "reason": r["excluded_reason"],
                              "partition": r["partition"], "variant": r["variant"],
                              "global_root_id": r["global_root_id"], "group_id": r["group_id"],
                              **({"sampling_roots": r["sampling_roots"]} if "sampling_roots" in r else {})}
                             for r in eligible if r["excluded_reason"]],
                "label_mapping_sha256": object_sha256(labels)}
        digest = object_sha256(body)
        receipt = {"sha256": digest, "body": body}
        batches = {}
        for partition, variant in sorted({(r["partition"], r["variant"]) for r in selected}):
            items = [(r, x) for r, x in zip(selected, results)
                     if r["partition"] == partition and r["variant"] == variant]
            model = self.models[variant]
            activation = np.full((len(items), 8, model.width), np.nan, dtype=np.float32)
            valid = np.zeros(len(items), dtype=bool)
            for i, (_, result) in enumerate(items):
                note = result[0].get("note_final")
                if note and note["values"] is not None:
                    position = next(k for k, p in enumerate(note["positions"]) if p["name"] == "note_final")
                    activation[i] = note["values"][:, position, :]
                    valid[i] = True
            rs = [r for r, _ in items]
            inputs = [r["inputs"] for r in rs]
            weights = [x["natural_source_weight"] for x in inputs]
            if any(x is None for x in weights) and not all(x is None for x in weights):
                raise DatasetError("Partially missing source weights")
            if not any(x is None for x in weights) and sum(weights) <= 0:
                raise DatasetError("Source weights sum to zero")
            batches[(partition, variant)] = AnalysisRows(
                partition, variant, tuple(r["joins"]["record_id"] for r in rs),
                tuple(r["global_root_id"] for r in rs), tuple(r["group_id"] for r in rs),
                np.array([int(r["joins"]["task_id"][1:]) for r in rs]),
                np.array([labels[r["joins"]["record_id"]] for r in rs]), activation, model.layer_ids, valid,
                tuple(x[1] for _, x in items), tuple(x["note_text"] for x in inputs),
                tuple(x["causal_prefix_text"] for x in inputs),
                np.array([x["native_note_tokens"] for x in inputs]),
                np.array([x["stance_onehot"] for x in inputs]), np.array([x["indicators"] for x in inputs]),
                self.indicator_names, self.stance_names, tuple(x["order"] for x in inputs),
                None if weights[0] is None else np.array(weights, dtype=float), True, digest,
                tuple(x[0] for _, x in items),
                tuple(r.get("sampling_roots", (r["group_id"],)) for r in rs)
                if any("sampling_roots" in r for r in rs) else None)
        _publish(target / f"canonical-index-v1-{digest}.json", receipt)
        return batches, receipt
