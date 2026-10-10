"""Voice audit for the manuscript (research-writing section 2). Run from a file, never typed into a shell.

Strips comments, control sequences and inline math from every .tex file given, then reports semicolons,
double-hyphen dashes, unicode em or en dashes, italic or bold commands, sentences that open with a digit or a
macro that renders as one, and phrases that narrate unrun work (section 23). Hyphenated compounds are not
counted. A self-test runs first on lines known to violate each rule, so a pattern that silently matches
nothing fails the audit.

    python scripts/voice_audit.py paper/paper.tex
"""
from __future__ import annotations

import re
import sys

NARRATION = ["not tested", "stops short", "we do not", "is left to", "future work", "beyond the scope",
             "remains open", "the obvious", "first experiment to add", "pending", "to be confirmed"]
CHECKS = {
    "semicolon": re.compile(r";"),
    "dash": re.compile(r"(?<!-)--(?!-)|\u2014|\u2013"),
    "emphasis": re.compile(r"\\(emph|textit|textbf|itshape|bfseries)\b"),
    "digit-start": re.compile(r"[.!?]\s+(?:\d|\\Pp[A-Za-z]+\{\})"),
    "narration": re.compile("|".join(r"\b" + re.escape(p) + r"\b" for p in NARRATION), re.I),
}
SKIP_ENVS = ("tabular", "tikzpicture")


def clean(line: str) -> str:
    line = re.sub(r"(?<!\\)%.*", "", line)
    line = re.sub(r"\$[^$]*\$", "M", line)
    line = line.replace("\\;", " ")
    line = re.sub(r"\\(cite[pt]?|citealp|ref|label|includegraphics|input|usepackage|bibliography\w*|url|"
                  r"graphicspath|newtheorem|documentclass|usetikzlibrary)\{[^}]*\}(\{[^}]*\})?", "X", line)
    return line


def audit(lines, name):
    hits, skip = [], 0
    for i, raw in enumerate(lines, 1):
        if any(f"\\begin{{{e}" in raw for e in SKIP_ENVS):
            skip += 1
        if skip:
            if any(f"\\end{{{e}" in raw for e in SKIP_ENVS):
                skip -= 1
            continue
        text = clean(raw)
        nxt = clean(lines[i]) if i < len(lines) else ""
        for rule, rx in CHECKS.items():
            if rule == "digit-start":
                m = rx.search(text + " " + nxt.lstrip()) if text.rstrip()[-1:] in ".!?" else rx.search(text)
                if m:
                    hits.append((name, i, rule, raw.strip()[:110]))
                continue
            if rule == "emphasis":
                m = rx.search(re.sub(r"(?<!\\)%.*", "", raw))
            else:
                m = rx.search(text)
            if m:
                hits.append((name, i, rule, raw.strip()[:110]))
    return hits


def selftest():
    bad = {"semicolon": "A clause; another.", "dash": "A pause -- then more.", "emphasis": r"\emph{word}",
           "digit-start": r"It ends. \PpNBank{} checkpoints follow.", "narration": "This is future work."}
    for rule, line in bad.items():
        assert any(h[2] == rule for h in audit([line], "selftest")), f"self-test failed for {rule}"
    assert not audit(["A risk-adjusted, pool-aware estimate (Section~\\ref{sec:x})."], "selftest")


if __name__ == "__main__":
    selftest()
    total = []
    for path in sys.argv[1:]:
        total += audit(open(path, encoding="utf-8").read().splitlines(), path)
    for h in total:
        print(f"{h[0]}:{h[1]}  {h[2]:12s} {h[3]}")
    print(f"{len(total)} findings")
    sys.exit(1 if total else 0)
