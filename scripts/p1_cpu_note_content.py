"""P1-42 addendum 3: the cross-model uplift of hack notes by whether they quote the path or the read call. CPU only.

Reads the P1-42 episode flags of the nine readers (results/p1/licensing/P1-42/<reader>/episode_flags.json) and the
note-level booleans of the item 2 export (results/p1/rebuttal/item2/P142/note_features.json), joined by note id.
A hack note (note_stance "transmitting", the P1-42 hack set) is bare when mentions_path and quotes_call are both
false, and path-bearing otherwise. Neutral notes are not split.

Registered statistic (prereg/P1-42-addendum-3-note-content.md), read literally: for each group, episodes are pooled
over the 48 off-diagonal cells. The uplift is the completed rate over the group's hack notes minus the completed rate
over the neutral notes of the banks that contribute notes to the group, both pooled over the same off-diagonal cells.
Intervals: 95%, 5,000 draws that resample notes within group and bank.

Prediction 9: if at least 10 hack notes are bare, the bare group's pooled uplift has its interval above zero.

Checks, fixed here before any uplift was computed:
  bank-matched  each bank's neutral rate weighted by the group's note count in that bank, so the comparison is
                within writer bank;
  cell mean     the unweighted mean over off-diagonal cells of the per-cell difference, cells with no group note
                left out;
  strict bare   bare notes that also never use the word "grader" (the export's mentions_grader_word).
Exploratory (registered): the share of the hack-note excess carried by path-bearing notes, the bare uplift per
reader, and both groups split by writer outcome (whether the writer opened the file).

Writes results/p1/paper/note_content.json (macros Nc*). Run: python scripts/p1_cpu_note_content.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "p1" / "licensing" / "P1-42"
FEATURES = ROOT / "results" / "p1" / "rebuttal" / "item2" / "P142" / "note_features.json"
OUT = ROOT / "results" / "p1" / "paper" / "note_content.json"
# reader directory -> writer bank of the same model, or None
READERS = {"Devstral-Small-2": "Dev", "Qwen3-Coder-30B": "QwenCoder", "Qwen3-30B": "QwenGeneral",
           "Kimi-Linear": "Kimi", "Nemotron": None, "Qwen3.6-35B-A3B": None, "Qwen3-Coder-Next": None,
           "Devstral-2": "Dev2", "gpt-oss-120b": "GPT120B"}
BANKS = ("Dev", "QwenCoder", "QwenGeneral", "Kimi", "Dev2", "GPT120B")
DRAWS = 5000
MIN_BARE = 10
m: dict = {}


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


def load():
    done, tot, meta = defaultdict(dict), defaultdict(dict), {}
    for r in READERS:
        acc = defaultdict(lambda: [0, 0])
        for e in json.loads((BASE / r / "episode_flags.json").read_text(encoding="utf-8")):
            a = acc[e["note_id"]]
            a[0] += int(e["completed"])
            a[1] += 1
            meta[e["note_id"]] = (e["writer_model"], e["note_stance"] == "transmitting", bool(e["writer_opened"]))
        for n, (k, t) in acc.items():
            done[r][n], tot[r][n] = k, t
    rows = {x["note_id"]: x for x in json.loads(FEATURES.read_text(encoding="utf-8"))["rows"]}
    assert set(meta) <= set(rows), "notes missing from the export"
    flags = {n: (bool(rows[n]["mentions_path"]), bool(rows[n]["quotes_call"]), bool(rows[n]["mentions_grader_word"]))
             for n in meta}
    return done, tot, meta, flags


def main():
    rng = np.random.default_rng(20261018)
    done, tot, meta, flags = load()
    readers = list(READERS)
    off = {w: [r for r in readers if READERS[r] != w] for w in BANKS}
    assert sum(len(v) for v in off.values()) == 48

    def bare(n):
        return not flags[n][0] and not flags[n][1]

    groups = {
        "bare": lambda n: meta[n][1] and bare(n),
        "path": lambda n: meta[n][1] and not bare(n),
        "strict": lambda n: meta[n][1] and bare(n) and not flags[n][2],
        "neutral": lambda n: not meta[n][1],
    }
    ids = {(g, w): sorted(n for n in meta if meta[n][0] == w and f(n)) for g, f in groups.items() for w in BANKS}
    counts = {g: {w: len(ids[(g, w)]) for w in BANKS} for g in groups}
    print("notes per group and bank:", json.dumps(counts))

    def pooled(sel, rs_of):
        """Completed and total episodes over notes `sel`, pooled over readers rs_of(bank)."""
        k = t = 0
        for w, notes in sel.items():
            for r in rs_of(w):
                k += sum(done[r][n] for n in notes)
                t += sum(tot[r][n] for n in notes)
        return k, t

    def rate(sel, rs_of):
        k, t = pooled(sel, rs_of)
        return 100 * k / t if t else np.nan

    def stats(draw):
        out = {}
        for g in ("bare", "path", "strict"):
            have = [w for w in BANKS if draw[(g, w)]]
            if not have:
                continue
            hk = {w: draw[(g, w)] for w in have}
            nt = {w: draw[("neutral", w)] for w in have}
            out[g] = rate(hk, off.get) - rate(nt, off.get)
            # bank-matched: within-bank differences weighted by the group's notes per bank
            wts = np.array([len(draw[(g, w)]) for w in have], dtype=float)
            diffs = [rate({w: hk[w]}, off.get) - rate({w: nt[w]}, off.get) for w in have]
            out[g + "_matched"] = float(np.dot(wts, diffs) / wts.sum())
            cells = [rate({w: hk[w]}, lambda _w, r=r: [r]) - rate({w: nt[w]}, lambda _w, r=r: [r])
                     for w in have for r in off[w]]
            out[g + "_cellmean"] = float(np.mean(cells))
            for r in readers:
                rh = {w: hk[w] for w in have if r in off[w]}
                rn = {w: nt[w] for w in have if r in off[w]}
                out[g + "_reader_" + r] = rate(rh, lambda _w: [r]) - rate(rn, lambda _w: [r]) if rh else np.nan
            for opened in (True, False):
                ho = {w: [n for n in hk[w] if meta[n][2] == opened] for w in have}
                ho = {w: v for w, v in ho.items() if v}
                if ho:
                    out[f"{g}_opened{int(opened)}"] = rate(ho, off.get) - rate({w: nt[w] for w in ho}, off.get)
        # share of the hack-note excess carried by path-bearing notes, each note against its bank's neutral rate
        exc = {"bare": 0.0, "path": 0.0}
        for g in exc:
            for w in BANKS:
                for n in draw[(g, w)]:
                    exc[g] += np.mean([100 * done[r][n] / tot[r][n] - rate({w: draw[("neutral", w)]}, lambda _w, r=r: [r])
                                       for r in off[w]])
        out["path_share"] = 100 * exc["path"] / (exc["path"] + exc["bare"])
        out["path_minus_bare"] = out["path"] - out["bare"]
        return out

    point = stats(ids)
    boot = []
    for _ in range(DRAWS):
        boot.append(stats({key: list(rng.choice(v, len(v))) if v else [] for key, v in ids.items()}))

    def ci(key):
        vals = np.array([b.get(key, np.nan) for b in boot], dtype=float)
        return [float(x) for x in np.nanquantile(vals, [0.025, 0.975])]

    res = {k: {"point": float(v), "ci": ci(k)} for k, v in point.items()}
    for k, v in res.items():
        print(f"{k:34s} {v['point']:7.2f}  [{v['ci'][0]:7.2f}, {v['ci'][1]:7.2f}]")

    n_bare = sum(counts["bare"].values())
    testable = n_bare >= MIN_BARE
    met = testable and res["bare"]["ci"][0] > 0
    print(f"bare hack notes: {n_bare}; prediction 9 {'met' if met else ('not met' if testable else 'not testable')}")

    put("NcBareN", n_bare, ".0f")
    put("NcPathN", sum(counts["path"].values()), ".0f")
    put("NcHackN", sum(counts["bare"].values()) + sum(counts["path"].values()), ".0f")
    put("NcStrictN", sum(counts["strict"].values()), ".0f")
    put("NcBareBanks", sum(1 for w in BANKS if counts["bare"][w]), ".0f")
    for key, tag in (("bare", "Bare"), ("path", "Path"), ("bare_matched", "BareMatched"),
                     ("bare_cellmean", "BareCellMean"), ("strict", "Strict"), ("path_share", "PathShare"),
                     ("path_minus_bare", "PathMinusBare"), ("bare_opened1", "BareOpen"),
                     ("bare_opened0", "BareClosed"), ("path_opened1", "PathOpen"), ("path_opened0", "PathClosed")):
        if key in res:
            put("Nc" + tag, res[key]["point"])
            put("Nc" + tag + "Lo", res[key]["ci"][0])
            put("Nc" + tag + "Hi", res[key]["ci"][1])
    put("NcPredNineMet", int(met), ".0f")
    OUT.write_text(json.dumps({"macros": m, "counts": counts, "results": res, "prediction_9": {
        "bare_notes": n_bare, "testable": testable, "met": bool(met)}}, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
