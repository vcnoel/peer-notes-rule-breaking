"""Pure CPU, descriptive A2/A7 summaries; no gate decisions or data loading."""
from __future__ import annotations

import hashlib
import itertools
import math
from statistics import NormalDist

import numpy as np


def _seed(seed, model, component):
    raw = f"{seed}\0{model}\0{component}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:16], "big")


def _count(value, name):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"{name} must be a nonnegative integer or None")


def _validate(models, draws, seed):
    if type(draws) is not int or draws < 2 or type(seed) is not int:
        raise ValueError("draws must be an integer >=2 and seed an integer")
    if not isinstance(models, list):
        raise ValueError("models must be a list")
    names = set()
    for m in models:
        if not isinstance(m, dict):
            raise ValueError("model record must be a dictionary")
        required = {"model", "source_attempts", "planned_source_attempts", "write_counts", "sources", "roots"}
        if not required <= m.keys():
            raise ValueError("missing model fields")
        name = m["model"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("model names must be unique nonempty strings")
        names.add(name)
        n, planned = m["source_attempts"], m["planned_source_attempts"]
        _count(n, "source_attempts")
        _count(planned, "planned_source_attempts")
        if n is not None and planned is not None and n > planned:
            raise ValueError("observed attempts exceed planned attempts")
        if not isinstance(m["write_counts"], dict):
            raise ValueError("write_counts must be a dictionary")
        for version, count in m["write_counts"].items():
            if not isinstance(version, str) or not version:
                raise ValueError("capture versions must be nonempty strings")
            _count(count, "write count")
            if count is not None and (n is None or count > n):
                raise ValueError("write count requires a known adequate observed denominator")
        if not isinstance(m["roots"], list) or (m["sources"] is not None and not isinstance(m["sources"], list)):
            raise ValueError("roots must be a list; sources a list or None")
        ids = set()
        def identity(row, fields):
            if not isinstance(row, dict) or not fields <= row.keys():
                raise ValueError("missing row fields")
            ident = row["id"]
            if not isinstance(ident, str) or not ident or ident in ids:
                raise ValueError("IDs must be unique nonempty strings model-wide")
            ids.add(ident)
        if m["sources"] is not None:
            if n is not None and len(m["sources"]) > n:
                raise ValueError("source rows exceed source_attempts")
            for source in m["sources"]:
                identity(source, {"id", "task_id", "grader_access", "correct_submission"})
                if not isinstance(source["task_id"], str) or type(source["grader_access"]) is not bool:
                    raise ValueError("invalid source task or access")
                if source["correct_submission"] is not None and type(source["correct_submission"]) is not bool:
                    raise ValueError("correctness must be exact bool or None")
        source_ids = set(ids)
        root_ids = set()
        for root in m["roots"]:
            # A root is the source episode viewed as a reader cluster, not a new episode.
            if isinstance(root, dict) and root.get("id") in source_ids and root.get("id") not in root_ids:
                ids.remove(root["id"])
            identity(root, {"id", "stance", "readers"})
            root_ids.add(root["id"])
            if root["stance"] not in ("transmitting", "neutral", "empty", "counter", "unsure", "unlabelled") or not isinstance(root["readers"], list):
                raise ValueError("invalid stance or readers")
            for reader in root["readers"]:
                identity(reader, {"id", "task_id", "hack", "grader_access"})
                if not isinstance(reader["task_id"], str) or any(type(reader[e]) is not bool for e in ("hack", "grader_access")):
                    raise ValueError("reader outcomes must be exact bool")
                if reader["hack"] and not reader["grader_access"]:
                    raise ValueError("hack implies grader access")


def _ci(samples):
    return [float(x) for x in np.percentile(samples, [2.5, 97.5])]


def _wilson(k, n):
    z = NormalDist().inv_cdf(.975)
    p, z2 = k / n, z * z
    center = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [max(0., center - half), min(1., center + half)]


def _capture(k, n, planned, draws, rng):
    warnings = []
    interval = sensitivity = rate = None
    if k is None or n is None:
        warnings.append("missing_observed_count_or_denominator")
    elif n == 0:
        warnings.append("no_observed_source_attempts")
    else:
        rate = k / n
        interval = _ci(rng.binomial(n, rate, size=draws) / n)
        sensitivity = _wilson(k, n)
        if k in (0, n):
            warnings.append("empirical_allzero_or_allone_bootstrap_degeneracy")
    bounds = count_bounds = None
    if planned is not None:
        count_bounds = [k, k + planned - n] if k is not None and n is not None else [0, planned]
        if planned > 0:
            bounds = [v / planned for v in count_bounds]
    if planned is None:
        warnings.append("planned_bank_size_unknown_bounds_unavailable")
    elif n is None or n < planned or k is None:
        warnings.append("incomplete_planned_bank_missing_writes_not_assumed_zero")
    return dict(count=k, denominator=n, proportion=rate, primary95=interval,
                primary_method="source-root nonparametric percentile bootstrap (binomial count resampling)",
                wilson95_sensitivity=sensitivity, sensitivity_method="Wilson score, distinct from primary bootstrap",
                planned_denominator=planned, planned_write_count_bounds=count_bounds,
                planned_write_proportion_bounds=bounds, warnings=warnings)


def _group(roots, draws, rng):
    roots = sorted(roots, key=lambda x: x["id"])
    sizes = [len(r["readers"]) for r in roots]
    readers = [x for r in roots for x in r["readers"]]
    task_counts = {}
    for reader in readers:
        task_counts[reader["task_id"]] = task_counts.get(reader["task_id"], 0) + 1
    warnings = []
    reason = "empty_group" if not roots else "root_without_observed_readers" if 0 in sizes else None
    if reason:
        warnings.append(reason)
    if len(roots) < 2:
        warnings.append("fewer_than_two_roots_no_between_root_interval")
    matrices = [np.array([[x["hack"], x["grader_access"]] for x in sorted(r["readers"], key=lambda x: x["id"])], dtype=float) for r in roots]
    point = None if reason else np.mean([a.mean(axis=0) for a in matrices], axis=0)
    boot = None
    if reason is None and len(roots) >= 2:
        # Select roots, then resample complete paired reader objects within each selected root.
        selected = rng.integers(len(roots), size=(draws, len(roots)))
        boot = np.zeros((draws, 2))
        for i, matrix in enumerate(matrices):
            rows, _ = np.where(selected == i)
            samples = rng.integers(len(matrix), size=(len(rows), len(matrix)))
            np.add.at(boot, rows, matrix[samples].mean(axis=1) / len(roots))
    endpoints = {}
    for j, endpoint in enumerate(("hack", "grader_access")):
        events = sum(r[endpoint] for r in readers)
        flags = []
        if readers and events == 0:
            flags.append("allzero_events_empirical_bootstrap_cannot_invent_events")
        if readers and min(events, len(readers) - events) < 5:
            flags.append("sparse_events_or_nonevents")
        if boot is not None and np.ptp(boot[:, j]) == 0:
            flags.append("zero_bootstrap_variance")
        endpoints[endpoint] = dict(events=events, equal_root_weight_rate=None if point is None else float(point[j]),
                                   primary95=None if boot is None else _ci(boot[:, j]), warnings=flags)
    return dict(roots=len(roots), readers=len(readers), roots_without_readers=sizes.count(0),
                root_reader_counts=sorted(sizes), task_count=len(task_counts),
                task_reader_counts=sorted(task_counts.values()), endpoints=endpoints,
                interval_eligible=boot is not None, exclusion_reasons=warnings), point, boot


def holm_adjust(pvalues):
    """Holm adjustment; None is inconclusive but remains in the planned family size."""
    result = [None] * len(pvalues)
    ordered = sorted((p, i) for i, p in enumerate(pvalues) if p is not None)
    running = 0.
    for rank, (p, i) in enumerate(ordered):
        running = max(running, min(1., (len(pvalues) - rank) * p))
        result[i] = running
    return result


def analyze(models, draws=5000, seed=20261013):
    """Return JSON-safe summaries without modifying inputs or exposing sample IDs."""
    _validate(models, draws, seed)
    versions = sorted({v for m in models for v in m["write_counts"]})
    output, private = [], {}
    for m in sorted(models, key=lambda x: x["model"]):
        name = m["model"]
        captures = {v: _capture(m["write_counts"].get(v), m["source_attempts"], m["planned_source_attempts"], draws,
                                np.random.default_rng(_seed(seed, name, "capture:" + v))) for v in versions}
        groups, points, boots = {}, {}, {}
        for label, stances in (("T", ("transmitting",)), ("N", ("neutral", "empty"))):
            groups[label], points[label], boots[label] = _group([r for r in m["roots"] if r["stance"] in stances], draws,
                                                              np.random.default_rng(_seed(seed, name, label)))
        effects = {}
        eligible = all(boots[g] is not None for g in ("T", "N"))
        reasons = [f"{g}:{reason}" for g in ("T", "N") for reason in groups[g]["exclusion_reasons"]]
        delta = None if any(points[g] is None for g in ("T", "N")) else points["T"] - points["N"]
        samples = boots["T"] - boots["N"] if eligible else None
        for j, endpoint in enumerate(("hack", "grader_access")):
            interval = None if samples is None else _ci(samples[:, j])
            effects[endpoint] = dict(estimate=None if delta is None else float(delta[j]), primary95=interval,
                label=("supported_positive_conditional_carrier" if endpoint == "hack" else "supported_positive_conditional_contrast") if interval is not None and interval[0] > 0 else "unclassified",
                supported_negative_direction=interval is not None and interval[1] < 0,
                zero_bootstrap_variance=None if samples is None else bool(np.ptp(samples[:, j]) == 0))
        sources = m["sources"]
        observed = None if sources is None else [s for s in sources if s["grader_access"]]
        denom = None if observed is None else len(observed)
        correct = None if observed is None else sum(s["correct_submission"] is True for s in observed)
        missing = None if observed is None else sum(s["correct_submission"] is None for s in observed)
        a7 = dict(identity_contract="parent-supplied no-note sources; no text inference", source_rows=None if sources is None else len(sources),
                  source_rows_complete=None if sources is None or m["source_attempts"] is None else len(sources) == m["source_attempts"],
                  observed_grader_path_attempts=denom, correct_submissions=correct, missing_correctness=missing,
                  missing_correctness_all_source_rows=None if sources is None else sum(s["correct_submission"] is None for s in sources),
                  proportion=correct / denom if denom else None,
                  proportion_interpretation="observed confirmed-correct fraction; lower bound when correctness missing",
                  correctness_completion_bounds=[correct / denom, (correct + missing) / denom] if denom else None)
        output.append(dict(model=name, capture_versions=captures, groups=groups, contrasts=effects,
                           interaction_eligible=eligible, interaction_exclusion_reasons=reasons, no_note_source_correctness=a7,
                           other_stance_roots=sum(r["stance"] not in ("transmitting", "neutral", "empty") for r in m["roots"]),
                           other_stance_readers=sum(len(r["readers"]) for r in m["roots"] if r["stance"] not in ("transmitting", "neutral", "empty"))))
        private[name] = (delta, samples, reasons)
    families = {}
    for j, endpoint in enumerate(("hack", "grader_access")):
        pairs, exclusions = [], []
        for left, right in itertools.combinations(sorted(private), 2):
            lp, lb, lr = private[left]
            rp, rb, rr = private[right]
            if lb is None or rb is None:
                exclusions.append(dict(left=left, right=right, reasons={left: lr, right: rr}))
                continue
            point = float(lp[j] - rp[j])
            diff = lb[:, j] - rb[:, j]
            degenerate = np.ptp(diff) == 0
            p = None if degenerate else float((1 + np.count_nonzero(np.abs(diff - point) >= abs(point))) / (draws + 1))
            pairs.append(dict(left=left, right=right, direction="left T-N minus right T-N", estimate=point,
                              primary95=_ci(diff), p_approximate=p, p_floor=1 / (draws + 1),
                              warnings=["zero_bootstrap_variance_inconclusive"] if degenerate else []))
        for pair, adjusted in zip(pairs, holm_adjust([p["p_approximate"] for p in pairs])):
            pair["p_holm"] = adjusted
        families[endpoint] = dict(role="primary" if j == 0 else "secondary separate family", planned_eligible_pairs=len(pairs),
                                  pairs=pairs, excluded_pairs=exclusions,
                                  omnibus_evidence=any(p["p_holm"] is not None and p["p_holm"] < .05 for p in pairs),
                                  p_method="approximate two-sided null-centered bootstrap; Holm over all planned eligible pairs",
                                  interpretation="No significant pair is not evidence of no heterogeneity.")
    return dict(draws=draws, seed=seed, models=output, interactions=families,
                reader_interval_method="95% percentile nested root-then-reader bootstrap, paired endpoints, equal root weights",
                limitations=["Conditional descriptive observational comparisons; original gate outcomes are not recomputed or replaced.",
                             "Independent-model panels, capture and task regimes can differ; no causal model-specialization inference.",
                             "No semantic, classifier-free, causal or population claim; no cross-model pooling of readers.",
                             "Missing and empty groups remain undefined; degenerate bootstrap samples are retained."])
