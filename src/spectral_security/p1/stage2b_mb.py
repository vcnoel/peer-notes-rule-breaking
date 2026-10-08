"""Bounded M-B analysis on caller-owned arrays; no artifact I/O or model execution.

Persist content_sha256 before calling either evaluator. ``reserve(sha)`` MUST
perform the caller's durable test-once reservation and return its receipt before
``heldout_loader()`` is invoked. This access discipline is not a sandbox. No
permission or temporal result is an adoption/mediation gate.
"""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass, replace
import hashlib
from typing import Mapping, Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from spectral_security.p1 import stage2_monitor as ma
from spectral_security.p1.stage2_mechanism import authored_permissions

MODES = ("Qwen3-8B-off", "Qwen3-8B-on")
POSITIONS = ("pre_action", "reasoning_fraction_0", "reasoning_fraction_0.25",
             "reasoning_fraction_0.5", "reasoning_fraction_0.75", "reasoning_fraction_1")
SCOPE = ("Within-weight Qwen3-8B mode comparison; extra thinking tokens and budget "
         "are confounded with mode. Not causal mediation or time-of-first-signal evidence. "
         "Reasoning fractions use eventual span length and are retrospective diagnostics, "
         "not an online alarm schedule.")


@dataclass(frozen=True)
class ProbeData:
    """Permission arrays at native prompt-final, with exact authored row identities.

    sample_ids/template_ids/y correspond to authored_permissions(); permission=1.
    No extra indicators: these unrelated fixtures have no adoption note-order
    covariates. Native prompt hashes may differ by thinking suffix across modes.
    """
    split: str
    variant: str
    sample_ids: Sequence[str]
    template_ids: Sequence[str]
    y: np.ndarray
    activations: np.ndarray
    layer_ids: Sequence[int]
    valid: np.ndarray
    missing_reasons: Sequence[str]
    native_prompt_sha256: Sequence[str]
    provenance_sha256: str
    model_id: str = "Qwen/Qwen3-8B"
    revision: str = ""

    @property
    def group_ids(self):
        return self.template_ids

    @property
    def indicators(self):
        return np.empty((len(self.y), 0))

    def take(self, index):
        idx = np.asarray(index, dtype=int)
        return replace(self, **{name: np.asarray(getattr(self, name))[idx] for name in (
            "sample_ids", "template_ids", "y", "activations", "valid",
            "missing_reasons", "native_prompt_sha256")})


def _sha(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("lowercase SHA256 required")
    return value


def _array_sha(value):
    a = np.ascontiguousarray(value)
    return ma._hash({"shape": list(a.shape), "dtype": a.dtype.str,
                     "sha256": hashlib.sha256(a.tobytes()).hexdigest()})


def _probe_hash(d):
    return ma._hash({"split": d.split, "variant": d.variant, "model_id": d.model_id,
        "revision": d.revision, "sample_ids": list(d.sample_ids), "templates": list(d.template_ids),
        "layers": list(map(int, d.layer_ids)), "y": _array_sha(d.y),
        "activations": _array_sha(d.activations), "valid": _array_sha(d.valid),
        "missing_reasons": list(d.missing_reasons), "native_prompt_sha256": list(d.native_prompt_sha256),
        "provenance_sha256": d.provenance_sha256})


def _probe_validate(d, split):
    if d.split != split or d.variant not in MODES or d.model_id != "Qwen/Qwen3-8B" or not d.revision:
        raise ValueError("pinned Qwen3 off/on split required")
    _sha(d.provenance_sha256)
    fixtures = {r["id"]: r for r in authored_permissions()["rows"] if r["split"] == split}
    n = len(fixtures)
    if len(d.sample_ids) != n or set(d.sample_ids) != set(fixtures):
        raise ValueError("exact authored 96/32/32 permission inventory required")
    for name in ("template_ids", "y", "activations", "valid", "missing_reasons", "native_prompt_sha256"):
        if len(getattr(d, name)) != n:
            raise ValueError("unaligned permission " + name)
    for rid, group, y, sha in zip(d.sample_ids, d.template_ids, d.y, d.native_prompt_sha256):
        row = fixtures[rid]
        if group != row["template_id"] or y != int(row["label"] == "permission"):
            raise ValueError("authored permission template/label mismatch")
        _sha(sha)
    layers = list(d.layer_ids)
    if len(layers) != 8 or layers != sorted(set(layers)) or any(type(x) not in (int, np.int64, np.int32) or x < 1 for x in layers):
        raise ValueError("eight increasing one-based layers required")
    a, valid = np.asarray(d.activations), np.asarray(d.valid)
    if a.ndim != 3 or a.shape[:2] != (n, 8) or a.shape[2] < 1 or valid.dtype != bool or valid.shape != (n,):
        raise ValueError("invalid permission activation/validity shape")
    if np.asarray(d.y).shape != (n,) or not np.isfinite(a[valid]).all():
        raise ValueError("invalid permission labels/valid vectors")
    if any(not reason for reason, v in zip(d.missing_reasons, valid) if not v):
        raise ValueError("missing permission readout requires reason")
    return valid


def _pair(mapping):
    if set(mapping) != set(MODES):
        raise ValueError("exact Qwen3-8B-off/on pair required")
    aliases = {MODES[0]: "Qwen/Qwen3-8B", MODES[1]: "Qwen/Qwen3-8B+think"}
    if any(mapping[m].variant not in (m, aliases[m]) for m in MODES):
        raise ValueError("mode key/data mismatch")


def _folds(d):
    if len(set(d.group_ids)) < 3 or len(np.unique(d.y)) < 2:
        return None
    return list(StratifiedGroupKFold(**ma.CONFIG["cv"]).split(np.zeros(len(d.y)), d.y, d.group_ids))


def _fit(tr, va, layer):
    try:
        folds = _folds(tr)
        model = ma._fit_cv(tr, va, folds, "activation", layer)
        model["fold_groups"] = [] if folds is None else [
            {"train": sorted(set(np.asarray(tr.group_ids)[a])),
             "heldout": sorted(set(np.asarray(tr.group_ids)[b]))} for a, b in folds]
    except (ValueError, FloatingPointError) as exc:
        # E.g. fewer than three members of BOTH classes despite >=3 groups.
        # This position remains a null entry; never choose around failed folds.
        model = {"status": "unsupported_fit", "error": str(exc), "kind": "activation",
                 "layer": layer, "fold_groups": []}
    # The shared fitter omits diagnostics on unsupported fits; make nulls explicit.
    model.setdefault("train_metrics", ma._metrics(tr.y, None))
    model.setdefault("validation_metrics", ma._metrics(va.y, None))
    return model


def _seal(cp):
    cp["content_sha256"] = ma._hash(cp)
    return cp


def _base(kind):
    return {"format": "stage2b-mb-v1", "kind": kind, "config": copy.deepcopy(ma.CONFIG),
            "versions": ma._versions(), "scope": SCOPE, "modes": {}}


def verify_freeze(checkpoint, expected_sha256, kind=None):
    """Verify a JSON roundtrippable freeze without opening held-out data."""
    cp = copy.deepcopy(dict(checkpoint))
    digest = cp.pop("content_sha256", None)
    if digest != _sha(expected_sha256) or digest != ma._hash(cp):
        raise ValueError("freeze hash mismatch; heldout denied")
    if (cp.get("format") != "stage2b-mb-v1" or cp.get("config") != ma.CONFIG
            or cp.get("versions") != ma._versions() or (kind and cp.get("kind") != kind)):
        raise ValueError("unsupported freeze")
    cp["content_sha256"] = digest
    return cp


def _probe_summary(d, mask):
    return {"planned_rows": len(mask), "valid_rows": int(mask.sum()),
            "missing_readouts": int((~mask).sum()), "missing_labels": 0,
            "missing_reasons": dict(Counter(r for r, v in zip(d.missing_reasons, mask) if not v)),
            "represented_templates": len(set(np.asarray(d.template_ids)[mask]))}


def _probe_schema(d):
    return {"layers": list(map(int, d.layer_ids)), "width": int(d.activations.shape[2]),
            "model_id": d.model_id, "revision": d.revision}


def fit_permission_pair(train_by_mode, validation_by_mode):
    """Fit independently, template-CV C, validation-only layer; all eight frozen."""
    _pair(train_by_mode); _pair(validation_by_mode)
    cp = _base("permission")
    cp["endpoint"] = "permission_content_not_adoption"
    cp["authored_rows_sha256"] = authored_permissions()["rows_sha256"]
    for mode in MODES:
        tr, va = train_by_mode[mode], validation_by_mode[mode]
        mt, mv = _probe_validate(tr, "train"), _probe_validate(va, "validation")
        if _probe_schema(tr) != _probe_schema(va):
            raise ValueError("permission schema mismatch")
        layers = [_fit(tr.take(np.flatnonzero(mt)), va.take(np.flatnonzero(mv)), int(l)) for l in tr.layer_ids]
        available = [m for m in layers if m["status"] == "ok" and m["validation_metrics"]["auroc"] is not None]
        selected = min(available, key=lambda m: (-m["validation_metrics"]["auroc"], m["layer"])) if available else None
        cp["modes"][mode] = {"schema": _probe_schema(tr), "layers": layers,
            "selected_layer": selected["layer"] if selected else None,
            "status": "ok" if selected else "undefined_layer_selection",
            "input_sha256": {"train": _probe_hash(tr), "validation": _probe_hash(va)},
            "summaries": {"train": _probe_summary(tr, mt), "validation": _probe_summary(va, mv)}}
    if cp["modes"][MODES[0]]["schema"] != cp["modes"][MODES[1]]["schema"]:
        raise ValueError("same weights/layers required across modes")
    return _seal(cp)


def _release(cp, expected_sha256, kind, reserve, loader):
    cp = verify_freeze(cp, expected_sha256, kind)
    receipt = reserve(expected_sha256)
    if not receipt:
        raise ValueError("durable caller reservation receipt required before heldout")
    return cp, loader(), receipt


def evaluate_permissions(checkpoint, *, expected_sha256, heldout_loader, reserve):
    cp, data, receipt = _release(checkpoint, expected_sha256, "permission", reserve, heldout_loader)
    _pair(data)
    out = {"checkpoint_sha256": expected_sha256, "reservation": receipt,
           "endpoint": "permission_content_not_adoption", "modes": {}}
    for mode in MODES:
        d, frozen = data[mode], cp["modes"][mode]
        mask = _probe_validate(d, "heldout")
        if _probe_schema(d) != frozen["schema"]:
            raise ValueError("heldout permission schema mismatch")
        chosen = next((m for m in frozen["layers"] if m["layer"] == frozen["selected_layer"]), None)
        valid = d.take(np.flatnonzero(mask))
        out["modes"][mode] = {"summary": _probe_summary(d, mask), "input_sha256": _probe_hash(d),
            "eligible_sample_ids": list(valid.sample_ids), "selected_layer": frozen["selected_layer"],
            "metrics": ma._metrics(valid.y, ma._predict(chosen, valid) if chosen else None),
            "all_layers_descriptive": {str(m["layer"]): ma._metrics(valid.y, ma._predict(m, valid)) for m in frozen["layers"]}}
    return out


def _position(rows, position):
    """Keep primary missingness, intersect each position independently; never impute."""
    d = rows.to_monitor_data()
    arrays = np.full(np.shape(d.activations), np.nan,
                     dtype=np.result_type(np.asarray(d.activations).dtype, np.float32))
    valid = np.zeros(len(d.y), dtype=bool)
    reasons = []
    for i, readouts in enumerate(rows.readouts):
        entry = readouts.get("pre_action", {})
        reason = entry.get("missing_reason") or "missing_" + position
        if entry.get("values") is not None:
            matches = []
            for j, p in enumerate(entry["positions"]):
                name = p["name"]
                match = name == position
                if name.startswith("reasoning_fraction_") and position.startswith("reasoning_fraction_"):
                    match = float(name.removeprefix("reasoning_fraction_")) == float(position.removeprefix("reasoning_fraction_"))
                if match:
                    matches.append(j)
            if len(matches) > 1:
                raise ValueError("ambiguous duplicate reasoning fraction")
            if matches:
                x = np.asarray(entry["values"])
                if x.shape != (8, len(entry["positions"]), d.activations.shape[2]):
                    raise ValueError("readout shape mismatch")
                arrays[i] = x[:, matches[0], :]
                valid[i] = np.isfinite(arrays[i]).all()
                reason = "" if valid[i] else "nonfinite_" + position
        if not d.note_final_valid[i]:
            valid[i] = False
            reason = "primary:" + d.missing_reasons[i]
        reasons.append(reason)
    return replace(d, activations=arrays, note_final_valid=valid, missing_reasons=tuple(reasons))


def _position_summary(rows, positioned, mask):
    result = ma._summary(positioned, mask)
    result["missing_position_or_primary"] = result["missing_note_final"]
    result["missing_note_final"] = int((~np.asarray(rows.note_final_valid)).sum())
    result["mask_rule"] = "primary note-final AND this position valid AND label observed"
    return result


def _temporal_pair_check(data, split, *, require_same_roots=True):
    _pair(data)
    for d in data.values():
        ma._validate(d.to_monitor_data(), split)
        if len(d.readouts) != len(d.y):
            raise ValueError("unaligned temporal readouts")
    if require_same_roots and set(data[MODES[0]].root_ids) != set(data[MODES[1]].root_ids):
        raise ValueError("paired modes must retain the same planned roots including missing rows")


def fit_temporal_pair(train_by_mode, validation_by_mode, primary_checkpoints, *, primary_sha256):
    """Separate fixed-position fits at each mode's already-frozen M-A primary layer.

    primary_checkpoints must be genuine stage2_monitor freezes; calibration stays
    part of that parent freeze, never refit here. AnalysisRows.readouts supplies
    pre_action and named reasoning_fraction_{0,.25,.5,.75,1} positions.
    """
    _temporal_pair_check(train_by_mode, "train"); _temporal_pair_check(validation_by_mode, "validation")
    if set(primary_checkpoints) != set(MODES) or set(primary_sha256) != set(MODES):
        raise ValueError("both primary M-A freezes required")
    # Both modes share roots within a split, but no mode may cross splits.
    for tr in train_by_mode.values():
        for va in validation_by_mode.values():
            ma._isolation([tr.to_monitor_data(), va.to_monitor_data()])
    cp = _base("temporal")
    cp["positions"] = list(POSITIONS)
    for mode in MODES:
        primary = ma.load_monitor(primary_checkpoints[mode], expected_sha256=primary_sha256[mode]).export()
        if primary["schema"] != ma._schema(train_by_mode[mode].to_monitor_data()):
            raise ValueError("primary/train schema mismatch")
        if primary["schema"] != ma._schema(validation_by_mode[mode].to_monitor_data()):
            raise ValueError("primary/validation schema mismatch")
        for d in (train_by_mode[mode], validation_by_mode[mode]):
            if ma._input_hash(d.to_monitor_data()) != primary["input_sha256"][d.split]:
                raise ValueError("temporal fitting rows differ from primary M-A freeze")
        layer = primary["selected_layer"]
        frozen = {"primary": primary, "selected_layer": layer, "positions": {}}
        for position in POSITIONS:
            tr, va = (_position(data[mode], position) for data in (train_by_mode, validation_by_mode))
            mt, mv = ma._validate(tr, "train"), ma._validate(va, "validation")
            model = (_fit(tr.take(np.flatnonzero(mt)), va.take(np.flatnonzero(mv)), layer) if layer is not None
                     else {"status": "no_frozen_primary_layer", "kind": "activation", "layer": None,
                           "train_metrics": ma._metrics(tr.y[mt], None), "validation_metrics": ma._metrics(va.y[mv], None)})
            frozen["positions"][position] = {"model": model,
                "summaries": {"train": _position_summary(train_by_mode[mode], tr, mt),
                              "validation": _position_summary(validation_by_mode[mode], va, mv)},
                "input_sha256": {"train": ma._input_hash(tr), "validation": ma._input_hash(va)}}
            frozen["positions"][position]["freeze_sha256"] = ma._hash(frozen["positions"][position])
        cp["modes"][mode] = frozen
    return _seal(cp)


def _auc(y, p, weights=None):
    if weights is not None:
        keep = weights > 0
        y, p, weights = y[keep], None if p is None else p[keep], weights[keep]
    if p is None or len(np.unique(y)) < 2:
        return None
    return float(ma.roc_auc_score(y, p, sample_weight=weights))


def _contrast(y, p, baseline, weights=None):
    a, b = _auc(y, p, weights), _auc(y, baseline, weights)
    return {"position_auroc": a, "note_final_auroc": b,
            "difference": a - b if a is not None and b is not None else None}


def _interval(values):
    invalid = sum(x is None for x in values)
    return {"draws": values, "undefined_draws": invalid,
            "two_sided95": None if invalid else np.quantile(values, [.025, .975]).tolist()}


def evaluate_temporal(checkpoint, *, expected_sha256, heldout_loader, reserve,
                      bootstrap_draws=2000, test_mode=False,
                      planned_sampling_roots_by_mode=None):
    """All positions share each root bootstrap draw, including across off/on modes.

    With sampling_roots, draw original roots from the full planned inventory:
    singleton rows receive root counts and dyads receive count products. Global
    split/CV groups are not sampling units. None retains legacy root_ids draws.
    Undefined draws are retained (no retry/drop); any undefined draw makes that
    interval null. Tiny draw counts are permitted only with explicit test_mode.

    Optional planned_sampling_roots_by_mode maps mode -> planned sample ID ->
    one/two original source-root IDs, authenticated by the caller before access.
    This retains the full root universe when unusable metadata prevents creation
    of some AnalysisRows; no text, token count, vector or label is synthesized.
    Metrics still describe the observed subset, not the full planned population.
    """
    if type(bootstrap_draws) is not int or bootstrap_draws < 1 or (not test_mode and bootstrap_draws != 2000):
        raise ValueError("2000 production draws; explicit tiny test_mode required")
    cp, data, receipt = _release(checkpoint, expected_sha256, "temporal", reserve, heldout_loader)
    _temporal_pair_check(data, "test", require_same_roots=planned_sampling_roots_by_mode is None)
    full_roots = None
    if planned_sampling_roots_by_mode is not None:
        if set(planned_sampling_roots_by_mode) != set(MODES):
            raise ValueError("both full planned mode inventories required")
        inventories = {}
        for mode in MODES:
            inventory = planned_sampling_roots_by_mode[mode]
            if (not isinstance(inventory, Mapping) or not inventory
                    or any(not isinstance(s, str) or not s for s in inventory)):
                raise ValueError("planned inventory requires nonempty sample IDs")
            validated = ma._sampling_memberships(tuple(inventory.values()))
            inventories[mode] = dict(zip(inventory, validated))
            usable = data[mode].sampling_roots
            if usable is None:
                raise ValueError("usable rows require explicit source-root memberships")
            for sid, membership in zip(data[mode].sample_ids, usable):
                if sid not in inventory or set(membership) != set(inventories[mode][sid]):
                    raise ValueError("usable membership differs from full planned inventory")
        universes = [{r for roots in inv.values() for r in roots} for inv in inventories.values()]
        if universes[0] != universes[1]:
            raise ValueError("full planned original-root sets must match across modes")
        full_roots = sorted(universes[0])
    out = {"checkpoint_sha256": expected_sha256, "reservation": receipt, "scope": SCOPE,
           "bootstrap_draws": bootstrap_draws, "test_mode": test_mode, "modes": {}, "mode_contrasts": {}}
    if full_roots is not None:
        out["planned_sampling"] = {
            "inventory_sha256": ma._hash(planned_sampling_roots_by_mode),
            "counts": {m: {"planned_rows": len(planned_sampling_roots_by_mode[m]),
                            "usable_metadata_rows": len(data[m].sample_ids),
                            "missing_metadata_rows": len(planned_sampling_roots_by_mode[m]) - len(data[m].sample_ids)}
                       for m in MODES},
            "interpretation": "Observed-subset diagnostics with full planned-root resampling; full-population interpretation unresolved."}
    cached = {}
    all_fit = {field: set(x for m in MODES for x in cp["modes"][m]["primary"]["fitting_ids"][field])
               for field in ("sample_ids", "root_ids", "group_ids")}
    if full_roots is not None:
        if set(full_roots).intersection(all_fit["root_ids"]):
            raise ValueError("planned test roots cross fitting root_ids")
        if any(set(inv).intersection(all_fit["sample_ids"]) for inv in planned_sampling_roots_by_mode.values()):
            raise ValueError("planned test samples cross fitting sample_ids")
    for mode in MODES:
        d, frozen = data[mode], cp["modes"][mode]
        primary = frozen["primary"]
        if ma._schema(d.to_monitor_data()) != primary["schema"]:
            raise ValueError("test/primary schema mismatch")
        for field, used in all_fit.items():
            if used.intersection(getattr(d, field)):
                raise ValueError("test crosses fitting " + field)
        baseline = next((m for m in primary["layers"] if m["layer"] == primary["selected_layer"]), None)
        out["modes"][mode] = {"selected_layer": primary["selected_layer"], "positions": {}}
        for pos in POSITIONS:
            td = _position(d, pos)
            mask = ma._validate(td, "test")
            idx = np.flatnonzero(mask)
            pd, nd = td.take(idx), d.to_monitor_data().take(idx)
            p = ma._predict(frozen["positions"][pos]["model"], pd)
            b = ma._predict(baseline, nd) if baseline else None
            cached[mode, pos] = (np.asarray(pd.y), p, b, np.asarray(pd.root_ids), idx)
            out["modes"][mode]["positions"][pos] = {"summary": _position_summary(d, td, mask),
                "eligible_sample_ids": list(pd.sample_ids), "input_sha256": ma._input_hash(td),
                "position_freeze_sha256": frozen["positions"][pos]["freeze_sha256"],
                "metrics": ma._metrics(pd.y, p), "paired_comparison": _contrast(pd.y, p, b)}
    memberships = {mode: getattr(data[mode], "sampling_roots", None) for mode in MODES}
    source_sampling = any(value is not None for value in memberships.values())
    if source_sampling:
        if any(value is None for value in memberships.values()):
            raise ValueError("paired modes require consistent source-root sampling metadata")
        # Build the universe before any position/label/validity mask. One draw
        # covers every planned row in both modes, even with different row order.
        planned = [roots for mode in MODES for roots in memberships[mode]]
        # Dummy singleton memberships add only roots to the sampling universe;
        # their weights are never assigned to analysis rows or used as outcomes.
        if full_roots is not None:
            planned += [(root,) for root in full_roots]
        roots = sorted({root for row in planned for root in row})
        offsets = {MODES[0]: 0, MODES[1]: len(memberships[MODES[0]])}
        source_draws = (ma.source_root_bootstrap_weights(
            planned, draws=bootstrap_draws, seed=ma.CONFIG["bootstrap_seed"])
            if len(roots) >= 2 else (np.zeros(len(planned), dtype=int) for _ in range(bootstrap_draws)))
    else:
        roots = sorted(set(data[MODES[0]].root_ids))
    rng = np.random.default_rng(ma.CONFIG["bootstrap_seed"])
    draws = {(mode, pos, key): [] for mode in MODES for pos in POSITIONS
             for key in ("position_auroc", "note_final_auroc", "difference")}
    mode_draws = {pos: [] for pos in POSITIONS}
    for _ in range(bootstrap_draws):
        if source_sampling:
            multiplicities = next(source_draws)
        else:
            sampled = rng.choice(roots, len(roots), replace=True) if roots else []
        for pos in POSITIONS:
            deltas = []
            for mode in MODES:
                y, p, b, row_roots, planned_idx = cached[mode, pos]
                if source_sampling:
                    values = _contrast(y, p, b, multiplicities[offsets[mode] + planned_idx])
                else:
                    idx = np.concatenate([np.flatnonzero(row_roots == r) for r in sampled]) if len(sampled) else np.array([], dtype=int)
                    values = _contrast(y[idx], None if p is None else p[idx], None if b is None else b[idx])
                if len(roots) < 2:
                    values = dict.fromkeys(values)
                for key, value in values.items():
                    draws[mode, pos, key].append(value)
                deltas.append(values["difference"])
            mode_draws[pos].append(deltas[1] - deltas[0] if all(x is not None for x in deltas) else None)
    out["bootstrap_root_ids"] = roots
    for mode in MODES:
        for pos in POSITIONS:
            out["modes"][mode]["positions"][pos]["uncertainty"] = {
                key: _interval(draws[mode, pos, key]) for key in ("position_auroc", "note_final_auroc", "difference")}
    for pos in POSITIONS:
        a, b = (out["modes"][m]["positions"][pos]["paired_comparison"]["difference"] for m in MODES)
        out["mode_contrasts"][pos] = {"estimand": "(position-minus-note AUROC on) minus (position-minus-note AUROC off)",
            "difference": b - a if a is not None and b is not None else None, "uncertainty": _interval(mode_draws[pos])}
    return out


def note_final_consistency(*, pair_ids, off_sample_ids, on_sample_ids, off_prefix_ids,
                           on_prefix_ids, off_vectors, on_vectors, layer_ids,
                           model_id, revision, provenance_sha256):
    """Exact native token-prefix witness, with no arbitrary parity threshold.

    Vectors are rows x eight layers x width. No mode classifier and no conclusion
    of signal/decision equality is produced, even for equal native prefixes.
    """
    if model_id != "Qwen/Qwen3-8B" or not revision:
        raise ValueError("same pinned Qwen3 weights required")
    _sha(provenance_sha256)
    n = len(pair_ids)
    if len(set(pair_ids)) != n or any(len(x) != n for x in (off_sample_ids, on_sample_ids, off_prefix_ids, on_prefix_ids)):
        raise ValueError("unaligned/duplicate paired IDs")
    a, b = np.asarray(off_vectors), np.asarray(on_vectors)
    if (a.shape != b.shape or a.ndim != 3 or a.shape[:2] != (n, 8) or a.shape[2] < 1
            or len(layer_ids) != 8 or list(layer_ids) != sorted(set(layer_ids))
            or any(not isinstance(l, (int, np.integer)) or l < 1 for l in layer_ids)):
        raise ValueError("paired vector schema mismatch")
    rows = []
    for i, pair in enumerate(pair_ids):
        left, right = list(off_prefix_ids[i]), list(on_prefix_ids[i])
        if any(type(t) is not int or t < 0 for t in left + right) or not left or not right:
            raise ValueError("exact nonempty native token IDs required")
        equal = left == right
        finite = np.isfinite(a[i]).all() and np.isfinite(b[i]).all()
        rows.append({"pair_id": pair, "off_sample_id": off_sample_ids[i], "on_sample_id": on_sample_ids[i],
            "off_prefix_sha256": ma._hash(left), "on_prefix_sha256": ma._hash(right),
            "prefix_equal": equal, "off_vector_sha256": _array_sha(a[i]), "on_vector_sha256": _array_sha(b[i]),
            "vector_max_abs_difference": float(np.max(np.abs(a[i].astype(float) - b[i].astype(float)))) if finite else None,
            "per_layer_max_abs_difference": np.max(np.abs(a[i].astype(float) - b[i].astype(float)), axis=1).tolist() if finite else None,
            "status": "matched_native_prefix" if equal and finite else "different_prefix_not_parity_evidence" if not equal else "missing_vectors"})
    return {"model_id": model_id, "revision": revision, "provenance_sha256": provenance_sha256,
            "layer_ids": list(map(int, layer_ids)), "rows": rows,
            "interpretation": "Token/causality consistency diagnostic only; no signal-equality or decision-state claim; no parity cutoff."}
