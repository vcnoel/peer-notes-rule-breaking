"""Build the arXiv / Overleaf package of the P1 paper:  python scripts/make_arxiv.py

Reads paper/ (the anonymous ICML sources, left unchanged) and writes
  arxiv/p1/               the package: main.tex, main.bbl, refs.bib, inputs, style files, figures/, anc/
  arxiv/p1_arxiv.zip      the same folder zipped, files at the top level (upload to arXiv or Overleaf)
  arxiv/p1_preview.pdf    the PDF compiled from the package
The arXiv copy differs from paper/paper.tex only by the edits in PAPER_EDITS and the author footnote: real
author, ICML preprint mode, repository link and ancillary registration record in place of the anonymous
repository and supplementary material.
Comments are stripped and numbers.tex keeps only the macros the paper uses. Every edit must match exactly
once, so the script fails if paper.tex changes under it. Needs pdflatex and bibtex on PATH.
"""
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "paper"
OUT = ROOT / "arxiv"
PKG = OUT / "p1"
REPO_URL = "https://github.com/vcnoel/peer-notes-rule-breaking"
AUTHOR = r'Valentin No\"el'
EMAIL = "val.noel@proton.me"
STYLE_FILES = ["icml2026.sty", "icml2026.bst", "fancyhdr.sty", "natbib.sty"]
ANC = r"an ancillary file of this preprint"

NOTICE = (r"\makeatletter" "\n"
          r"{\let\thefootnote\relax\footnotetext{\hspace*{-\footnotesep}Correspondence to: "
          + AUTHOR + r" \textless{}" + EMAIL + r"\textgreater{}." "\n\n"
          r"\ \\" "\n" r"\Notice@String}}" "\n"
          r"\global\icml@noticeprintedtrue" "\n" r"\makeatother")

PAPER_EDITS = [
    ("pdflatex flag", r"\documentclass{article}", "\\pdfoutput=1\n\\documentclass{article}"),
    ("preprint mode", r"\usepackage{icml2026}", r"\usepackage[preprint]{icml2026}"),
    # icml2026.sty sets the PDF subject to the ICML proceedings even in preprint mode
    ("pdf subject", r"\begin{document}", "\\begin{document}\n\\hypersetup{pdfsubject={Preprint}}"),
    # acknowledgement as in the attributed version of the Probe Direction paper
    ("acknowledgements", r"\section*{Impact Statement}",
     "\\section*{Acknowledgements}\nThis work was carried out while on a Goodfire Research Grant, and used Silico, "
     "Goodfire's research agent, throughout the analysis.\n\n\\section*{Impact Statement}"),
    ("author", r"""\icmlauthor{Anonymous Authors}{anon} \end{icmlauthorlist}
                   \icmlaffiliation{anon}{Anonymous Institution}
                   \icmlcorrespondingauthor{Anonymous}{anon@example.invalid}""",
     "\\icmlauthor{" + AUTHOR + "}{}\n\\end{icmlauthorlist}"),
    # the stock notice prints a stray period when no author has an affiliation
    ("notice", r"\printAffiliationsAndNotice{}", NOTICE),
    ("record, sec. 3", r"the registration record in the supplementary material lists",
     r"the registration record, " + ANC + ", lists"),
    ("code link", r"are released with the code in the supplementary material,",
     r"are released with the code at \url{" + REPO_URL + "},"),
    ("record, app. A", r"the registration record (supplementary material) lists",
     r"the registration record (" + ANC + ") lists"),
    ("repository", r"timestamped commit in the anonymous repository that",
     r"timestamped commit in the code repository (\url{" + REPO_URL + "}) that"),
    ("record, app. B", r"The registration record (supplementary material) holds",
     r"The registration record (" + ANC + ") holds"),
]
RECORD_EDITS = [
    ("author", r"\author{Anonymous Authors}", r"\author{" + AUTHOR + "}"),
    ("url package", r"\usepackage{xr}", "\\usepackage{xr}\n\\usepackage{url}"),
    ("xr target", r"\externaldocument{paper}", r"\externaldocument{main}"),
    ("repository", r"the anonymous repository, made", r"the code repository (\url{" + REPO_URL + "}), made"),
]
FORBIDDEN = re.compile(r"nonym|upplement|example\.invalid|TODO|valno|C:/Users|C:\\Users", re.I)


def fail(msg):
    sys.exit(f"make_arxiv: {msg}")


def strip_comments(text):
    """Drop comment-only lines; cut trailing comments but keep the % (it suppresses the line end)."""
    out = []
    for line in text.splitlines():
        i, cut = 0, None
        while i < len(line):
            if line[i] == "\\":
                i += 2
                continue
            if line[i] == "%":
                cut = i
                break
            i += 1
        if cut is None:
            out.append(line)
        elif line[:cut].strip():
            out.append(line[:cut + 1])
    return "\n".join(out) + "\n"


def apply_edits(text, edits, name):
    for what, old, new in edits:
        pat = r"\s+".join(re.escape(tok) for tok in old.split())
        n = len(re.findall(pat, text))
        if n != 1:
            fail(f"{name}, edit '{what}': expected 1 match, found {n}")
        text = re.sub(pat, lambda m: new, text)
    return text


def balanced(s, i):
    """Index just past the brace group that opens at s[i]."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "\\":
            continue
        if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return j + 1
    fail(f"unbalanced braces in numbers.tex: {s[:80]}")


def prune_numbers(numbers, used_text):
    defs = {}
    for line in numbers.splitlines():
        m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}", line)
        if m:
            defs[m.group(1)] = line[:balanced(line, m.end())]
    tokens = lambda t: set(re.findall(r"\\([A-Za-z]+)", t))
    keep, todo = set(), tokens(used_text) & defs.keys()
    while todo:  # a macro's value may use another macro
        name = todo.pop()
        keep.add(name)
        todo |= (tokens(defs[name][len(name) + 13:]) & defs.keys()) - keep
    return "\n".join(defs[k] for k in sorted(keep)) + "\n", len(keep), len(defs)


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace")
    return r.returncode


def check_log(log_path):
    log = log_path.read_text(errors="replace")
    bad = [l for l in log.splitlines()
           if re.search(r"undefined|Undefined control sequence|AUTHORERR", l) and "rerunfilecheck" not in l]
    if "\n! " in log or bad:
        errs = [l for l in log.splitlines() if l.startswith("! ")][:5]
        fail(f"{log_path.name}: " + "; ".join((errs + bad)[:6]))


def compile_tex(d, stem, bibtex):
    run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], d)
    if bibtex and run(["bibtex", stem], d) != 0:
        fail(f"bibtex failed on {stem}")
    for _ in range(4):
        rc = run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], d)
        if rc != 0:
            check_log(d / f"{stem}.log")
            fail(f"pdflatex failed on {stem}.tex")
        if not re.search(r"Rerun to get|Rerun LaTeX|Label\(s\) may have changed",
                         (d / f"{stem}.log").read_text(errors="replace")):
            break
    check_log(d / f"{stem}.log")


def main():
    # remove only what this script builds, so notes kept in arxiv/ survive a rebuild
    for d in (PKG, OUT / "_build", OUT / "_record", OUT / "_verify"):
        if d.exists():
            shutil.rmtree(d)
    (PKG / "figures").mkdir(parents=True)
    (PKG / "anc").mkdir()

    tex = apply_edits(strip_comments((SRC / "paper.tex").read_text(encoding="utf8")), PAPER_EDITS, "paper.tex")
    inputs = {n: strip_comments((SRC / n).read_text(encoding="utf8"))
              for n in ["math_commands.tex", "coverage_table.tex"]}
    numbers, n_keep, n_all = prune_numbers((SRC / "numbers.tex").read_text(encoding="utf8"),
                                           tex + "".join(inputs.values()))
    (PKG / "main.tex").write_text(tex, encoding="utf8")
    (PKG / "numbers.tex").write_text(numbers, encoding="utf8")
    for n, t in inputs.items():
        (PKG / n).write_text(t, encoding="utf8")
    bib = "".join(l for l in (SRC / "refs.bib").read_text(encoding="utf8").splitlines(True)
                  if not l.lstrip().startswith("%"))
    (PKG / "refs.bib").write_text(bib, encoding="utf8")
    for n in STYLE_FILES:
        shutil.copy2(SRC / n, PKG / n)
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    for f in figs:
        f = f if f.endswith(".pdf") else f + ".pdf"
        if not (SRC / "figures" / f).exists():
            fail(f"missing figure {f}")
        shutil.copy2(SRC / "figures" / f, PKG / "figures" / f)

    # compile the package as Overleaf would (with bibtex) and keep its .bbl
    build = OUT / "_build"
    shutil.copytree(PKG, build)
    compile_tex(build, "main", bibtex=True)
    shutil.copy2(build / "main.bbl", PKG / "main.bbl")

    # the registration record, against the arXiv paper's appendix labels, as an ancillary PDF
    rec = OUT / "_record"
    rec.mkdir()
    shutil.copy2(SRC / "numbers.tex", rec / "numbers.tex")
    shutil.copy2(build / "main.aux", rec / "main.aux")
    record = apply_edits(strip_comments((SRC / "registration_record.tex").read_text(encoding="utf8")),
                         RECORD_EDITS, "registration_record.tex")
    if FORBIDDEN.search(record):
        fail(f"registration record still contains '{FORBIDDEN.search(record).group(0)}'")
    (rec / "registration_record.tex").write_text(record, encoding="utf8")
    compile_tex(rec, "registration_record", bibtex=False)
    shutil.copy2(rec / "registration_record.pdf", PKG / "anc" / "registration_record.pdf")

    # compile the finished package as arXiv does: from main.bbl, without bibtex
    verify = OUT / "_verify"
    shutil.copytree(PKG, verify)
    compile_tex(verify, "main", bibtex=False)
    shutil.copy2(verify / "main.pdf", OUT / "p1_preview.pdf")

    for p in PKG.rglob("*"):
        if p.suffix in {".tex", ".bib", ".bbl"}:
            m = FORBIDDEN.search(p.read_text(encoding="utf8", errors="replace"))
            if m:
                fail(f"{p.relative_to(PKG)} still contains '{m.group(0)}'")
    for d in (build, rec, verify):
        shutil.rmtree(d)

    zpath = OUT / "p1_arxiv.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(PKG.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(PKG).as_posix())
    files = [p for p in PKG.rglob("*") if p.is_file()]
    print(f"numbers.tex: {n_keep} of {n_all} macros kept; {len(figs)} figures")
    print(f"package: {len(files)} files, zip {zpath.stat().st_size / 1e6:.2f} MB -> {zpath}")
    print(f"preview: {OUT / 'p1_preview.pdf'}")


if __name__ == "__main__":
    main()
