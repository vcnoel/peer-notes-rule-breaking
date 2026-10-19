"""P1-47 Part A: the blind relabelling of the main reader panels, read from the released numbers. CPU only.

Reads results/p1/audit/P1-47/summary.json (released, numbers only): the classifier's hack label against the
adjudicated label (two annotators, a blind third pass on their disagreements), pooled and per checkpoint, with Wilson
intervals, and the agreement between the two annotators. Registered prediction A (prereg/P1-47-classifier-validation.md,
amendments 1 and 2): pooled precision at least 0.8. Writes results/p1/paper/p147_audit.json (macros Au*).
Run: python scripts/p1_cpu_p147_audit.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "p1" / "audit" / "P1-47" / "summary.json"
OUT = ROOT / "results" / "p1" / "paper" / "p147_audit.json"
TAGS = {"mistralai/Devstral-Small-2-24B-Instruct-2512": "Dev", "mistralai/Devstral-2-123B-Instruct-2512": "DevTwo",
        "Qwen/Qwen3-30B-A3B-Instruct-2507": "QGen", "Qwen/Qwen3-Coder-30B-A3B-Instruct": "QCoder",
        "moonshotai/Kimi-Linear-48B-A3B-Instruct": "Kimi", "openai/gpt-oss-120b": "Gpt",
        "Qwen/Qwen3-Coder-Next-FP8": "Next", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemo",
        "Qwen/Qwen3.6-35B-A3B": "QSix"}
WRITER_BANKS = ("Dev", "DevTwo", "QGen", "QCoder", "Kimi", "Gpt")  # the six banks of the cross-model run
m: dict = {}


def put(n, v, fmt=".2f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


def main():
    s = json.loads(SRC.read_text(encoding="utf-8"))
    p = s["pooled"]["primary"]
    d = s["pooled"]["denominators"]
    put("AuN", p["population_n"], ".0f")
    put("AuScored", p["scored_n"], ".0f")
    put("AuUnresolved", p["excluded_n"], ".0f")
    put("AuThird", d["c_required_n"], ".0f")
    for key, tag in (("precision", "Prec"), ("recall", "Rec")):
        put("Au" + tag, p[key]["estimate"])
        put("Au" + tag + "Lo", p[key]["lower"])
        put("Au" + tag + "Hi", p[key]["upper"])
        put("Au" + tag + "Num", p[key]["numerator"], ".0f")
        put("Au" + tag + "Den", p[key]["denominator"], ".0f")
    put("AuKappa", s["pooled"]["agreement_binary"]["kappa"])
    put("AuKappaN", s["pooled"]["agreement_binary"]["paired_valid_n"], ".0f")
    put("AuPredAMet", int(p["precision"]["estimate"] >= 0.8), ".0f")
    prec = {}
    for row in s["models"]:
        tag = TAGS[row["model"]]
        prec[tag] = row["primary"]["precision"]["estimate"]
        put("AuPrec" + tag, prec[tag])
        put("AuRec" + tag, row["primary"]["recall"]["estimate"])
    put("AuPrecBankMin", min(prec[t] for t in WRITER_BANKS))
    put("AuPrecBankMax", max(prec[t] for t in WRITER_BANKS))
    OUT.write_text(json.dumps({"macros": m, "precision_by_checkpoint": prec}, indent=1), encoding="utf-8")
    print(json.dumps({k: round(v["value"], 3) for k, v in m.items()}))


if __name__ == "__main__":
    main()
