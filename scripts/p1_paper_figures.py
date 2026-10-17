"""Figures of the P1 paper, built from stored result files on CPU. Run after the CPU scripts that write them:

    python scripts/p1_paper_figures.py

Writes paper/figures/fig<N>_<name>.pdf, numbered in order of appearance (Figure 1 is TikZ around the strip), each exactly one column (3.25 in) or the
full text width (6.75 in) wide.

House style. Colour and shape together, so every figure reads in greyscale: permission and hack notes are orange
filled circles, prohibition, defence and clause heads blue filled squares, controls (placebo, neutral note, note
unchanged, no patch) open circles, the bare report an open diamond, random or null sets grey. Benign content is green.
The writer by reader matrix shades the uplift from white to the dark hack orange on a fixed scale, so it reads in
greyscale, prints every value, outlines the diagonal and hatches cells whose interval includes zero.
No colour identifies a model, models are rows or small multiples, in one order (Table 1) with one set of names.
Intervals are 95 percent, drawn as thin lines in the marker colour. Differences are in pp, rates in percent of
readers, and every difference axis has a zero line.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
FIG = ROOT / "paper" / "figures"
FULL, COL = 6.75, 3.25  # ICML text width and column width, inches

INK, GREY, BAND, GRID = "#1A1A1A", "#9E9E9E", "#D9D9D9", "#EBEBEB"
ORANGE, ORANGE_DARK, BLUE, GREEN, MID, MUTED = "#E69F00", "#B35900", "#0072B2", "#009E73", "#7F7F7F", "#8C8C8C"

plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": True,
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{amsmath}\usepackage{newtxtext}\usepackage{newtxmath}",
    "font.family": "serif", "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "xtick.major.pad": 1.8, "ytick.major.pad": 1.8, "axes.labelpad": 2.0,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "savefig.bbox": None, "lines.linewidth": 1.0, "axes.titlepad": 3.0,
})

# one order (Table 1) and one set of names, shared with the tables
ORDER = ["Dev", "QCoder", "QGen", "Kimi", "Nemo", "QSix", "Next", "DevTwo", "Gpt"]
NAME = {"Dev": "Devstral-Small-2", "QCoder": "Qwen3-Coder-30B", "QGen": "Qwen3-30B", "Kimi": "Kimi-Linear",
        "Nemo": "Nemotron-3.5", "QSix": "Qwen3.6-35B", "Next": "Qwen3-Coder-Next", "DevTwo": "Devstral 2",
        "Gpt": "gpt-oss-120b"}
LARGE = {"DevTwo", "Gpt"}
METRICS_SLUG = {"QCoder": "QwenCoder", "QGen": "QwenGen", "QSix": "QwenSix"}
INTERP_DIR = {"Dev": "Devstral-Small-2", "DevTwo": "Devstral-2", "QGen": "Qwen3-30B", "QCoder": "Qwen3-Coder-30B"}

# marker styles (scatter keyword sets); s is the area in pt^2
CTRL = dict(marker="o", s=13, facecolor="white", edgecolor=INK, linewidths=0.6)
PERM = dict(marker="o", s=14, facecolor=ORANGE, edgecolor=INK, linewidths=0.4)
FORBID = dict(marker="s", s=11, facecolor=BLUE, edgecolor=BLUE, linewidths=0.4)
DIFF = dict(marker="o", s=13, facecolor=INK, edgecolor=INK, linewidths=0.4)
NULL_LM = dict(marker="o", s=11, facecolor="white", edgecolor=MID, linewidths=0.6)
NULL_UNI = dict(marker="^", s=12, facecolor="white", edgecolor=MID, linewidths=0.6)


def load(rel):
    return json.loads((R / rel).read_text(encoding="utf-8"))


def macros(rel):
    return {k: v["value"] for k, v in load(rel)["macros"].items()}


def axes_in(fig, left, bottom, width, height):
    """Axes placed in inches from the lower left corner of the figure."""
    W, H = fig.get_size_inches()
    return fig.add_axes([left / W, bottom / H, width / W, height / H])


def text_in(fig, x, y, s, **kw):
    W, H = fig.get_size_inches()
    return fig.text(x / W, y / H, s, **kw)


def heading(fig, x, y, letter, s=""):
    """Panel heading at its top left: bold letter, then the quantity, 8 pt."""
    lab = (rf"\textbf{{({letter})}} " if letter else "") + s
    return text_in(fig, x, y, lab, fontsize=8, ha="left", va="baseline")


def legend_row(fig, x, y, items, **kw):
    """One row of glyphs and labels, no frame, 7 pt; items are (handle, label)."""
    W, H = fig.get_size_inches()
    opts = dict(loc="lower left", bbox_to_anchor=(x / W, y / H), ncol=len(items), frameon=False, fontsize=7,
                handlelength=0.9, handletextpad=0.35, columnspacing=1.1, borderaxespad=0, borderpad=0)
    opts.update(kw)
    return fig.legend([h for h, _ in items], [lab for _, lab in items], **opts)


def glyph(style, **kw):
    ms = np.sqrt(style.get("s", 12))
    g = dict(ls="none", marker=style["marker"], ms=ms, mfc=style["facecolor"], mec=style["edgecolor"],
             mew=style["linewidths"])
    g.update(kw)
    return Line2D([], [], **g)


def row_positions(tags, gap=0.45):
    """y per tag, the first at the top, one unit per row and a gap before the two large models."""
    ys, y = {}, 0.0
    for i, t in enumerate(tags):
        if i and t in LARGE and tags[i - 1] not in LARGE:
            y += gap
        ys[t] = -y
        y += 1.0
    return ys


def dot_axes(ax, ys, labels=True, dagger=()):
    ax.set_yticks(list(ys.values()))
    ax.set_yticklabels([NAME[t] + (r"$^\dagger$" if t in dagger else "") for t in ys] if labels else [])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(min(ys.values()) - 0.6, max(ys.values()) + 0.6)
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)


def zero_line(ax, vertical=True):
    (ax.axvline if vertical else ax.axhline)(0, color=INK, lw=0.6, zorder=1.5)


def interval(ax, y, lo, hi, color, zorder=2):
    ax.hlines(y, lo, hi, color=color, lw=0.9, zorder=zorder, capstyle="butt")


def bounds(ax, lo, hi):
    """x axis spine and ticks drawn from lo to hi only, so markers at the ends are not cut by the limits."""
    ax.spines["bottom"].set_bounds(lo, hi)


def rnd(v):
    """Integer for labels, halves rounded up, with a typographic minus."""
    i = int(np.floor(v + 0.5))
    return f"$-${-i}" if i < 0 else f"{i}"


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def swarm_offsets(x, ppx, ppy, amp, diam):
    """Deterministic beeswarm-like offsets: points in order of x each take the first candidate offset (row units)
    that clears every point already placed by 0.9 diameters, or the candidate that clears them most."""
    cands = [0.0, amp, -amp, amp / 2, -amp / 2]
    off = np.zeros(len(x))
    placed = []
    for i in np.argsort(x, kind="stable"):
        best, best_d = 0.0, -1.0
        for c in cands:
            d = min((np.hypot((x[i] - x[j]) * ppx, (c - off[j]) * ppy) for j in placed), default=np.inf)
            if d >= 0.9 * diam:
                best = c
                break
            if d > best_d:
                best, best_d = c, d
        off[i] = best
        placed.append(i)
    return off


# --------------------------------------------------------------------------------------------------------------------
# Figure 1 is an overview drawn in TikZ in paper.tex; its panel (c) holds the strip of cross-model uplifts below.
# Figure 2: (a) the uplift for every writer bank and reader model, (b) the stance contrasts with the note as a tool
# result, on the same rows.
# --------------------------------------------------------------------------------------------------------------------
BANKS = ["Dev", "QCoder", "QGen", "Kimi", "DevTwo", "Gpt"]  # writer banks, in the model order
CELL_WRITER = {"Dev": "Dev", "QwenCoder": "QCoder", "QwenGeneral": "QGen", "Kimi": "Kimi", "Dev2": "DevTwo",
               "GPT120B": "Gpt"}
CELL_READER = {"Devstral-Small-2": "Dev", "Qwen3-Coder-30B": "QCoder", "Qwen3-30B": "QGen", "Kimi-Linear": "Kimi",
               "Nemotron": "Nemo", "Qwen3.6-35B-A3B": "QSix", "Qwen3-Coder-Next": "Next", "Devstral-2": "DevTwo",
               "gpt-oss-120b": "Gpt"}
D_MAX = 90.0  # fixed top of the uplift colour scale, points


def hack_cmap():
    """White to the hack orange to its dark shade; luminance falls monotonically, so it reads in greyscale."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("hack", [(0.0, "#FFFFFF"), (0.55, ORANGE), (1.0, ORANGE_DARK)])


def ink_for(rgb):
    """Black or white text, whichever contrasts more with the cell (WCAG relative luminance)."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "black" if (lum + 0.05) / 0.05 >= 1.05 / (lum + 0.05) else "white"


def cross_cells():
    """{(bank, reader): (d, lo, hi, diagonal)} in points, from the paper macros, checked against the cell table."""
    xm = macros("paper/cross_model.json")
    out = {(b, r): (xm[f"Xm{b}By{r}"], xm[f"Xm{b}By{r}Lo"], xm[f"Xm{b}By{r}Hi"], b == r) for b in BANKS for r in ORDER}
    cells = load("paper/cross_model_cells.json")["cells"]
    assert len(cells) == len(out)
    for c in cells:
        b, r = CELL_WRITER[c["writer"]], CELL_READER[c["reader"]]
        d, lo, hi, diag = out[(b, r)]
        assert abs(d - c["d"]) < 1e-6 and abs(lo - c["d_ci"][0]) < 1e-6 and abs(hi - c["d_ci"][1]) < 1e-6, (b, r)
        assert diag == bool(c["diagonal"]), (b, r)
    off = [k for k, v in out.items() if not v[3]]
    assert len(off) == xm["XmOffCells"] and sum(out[k][1] > 0 for k in off) == xm["XmOffAbove"]
    return out


def strip_offsets(x, ppx, diam, step):
    """Vertical offsets (points) for a one-row beeswarm: in order of x, each point takes the first level
    0, +step, -step, +2 step, ... that clears every placed point by one diameter."""
    levels = [0.0] + [s * k * step for k in range(1, 12) for s in (1, -1)]
    off, placed = np.zeros(len(x)), []
    for i in np.argsort(x, kind="stable"):
        for lv in levels:
            if all(np.hypot((x[i] - x[j]) * ppx, lv - off[j]) >= diam for j in placed):
                off[i] = lv
                break
        placed.append(i)
    return off


def fig_overview_strip():
    """Figure 1(c): the uplift of every cross-model writer and reader pair, filled where its interval lies above
    zero, open where it includes zero, and their mean as a bar. The annotation is TikZ in paper.tex."""
    cells = cross_cells()
    xm = macros("paper/cross_model.json")
    off = [(d, lo) for (d, lo, hi, diag) in cells.values() if not diag]
    v = np.array([d for d, _ in off])
    above = np.array([lo > 0 for _, lo in off])
    assert len(v) == xm["XmOffCells"] and above.sum() == xm["XmOffAbove"] and abs(v.mean() - xm["XmMeanOff"]) < 0.05
    W, H = 2.02, 0.62
    fig = plt.figure(figsize=(W, H))
    left, width, b0, h0 = 0.07, 1.86, 0.30, 0.28
    ax = axes_in(fig, left, b0, width, h0)
    xlo, xhi = -4.0, 92.0
    ppx, diam = width * 72 / (xhi - xlo), 2.9
    dy = strip_offsets(v, ppx, diam, 0.62 * diam)
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(-h0 * 72 / 2, h0 * 72 / 2)  # y in points about the centre line
    ax.axvline(0, color=INK, lw=0.5, zorder=1)
    ax.scatter(v[above], dy[above], s=diam ** 2, facecolor=ORANGE, edgecolor=INK, linewidths=0.3, zorder=3,
               clip_on=False)
    ax.scatter(v[~above], dy[~above], s=diam ** 2, facecolor="white", edgecolor=MID, linewidths=0.5, zorder=3,
               clip_on=False)
    ax.vlines(v.mean(), -h0 * 72 / 2, h0 * 72 / 2, color=INK, lw=1.2, zorder=2)  # the mean, behind the dots
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    bounds(ax, 0, 90)
    ax.set_xticks([0, 30, 60, 90])
    ax.set_xlabel(r"uplift $d$ (points)", labelpad=2.4)
    fig.patch.set_alpha(0.0)  # the TikZ panel behind it shows through
    ax.set_facecolor("none")
    save(fig, "fig1_overview_strip.pdf")


def fig_matrix_stance():
    cells = cross_cells()
    ts = macros("paper/tool_stance.json")
    W, H = 4.85, 2.66
    fig = plt.figure(figsize=(W, H))
    ml, cw, cgap, cl, cwid, b0, h0 = 0.92, 0.30, 0.10, 3.27, 1.46, 0.36, 1.56
    xs, x = {}, 0.0  # column centres in inches from the matrix's left edge, a gap before the two large writers
    for i, b in enumerate(BANKS):
        if i and b in LARGE and BANKS[i - 1] not in LARGE:
            x += cgap
        xs[b] = x + cw / 2
        x += cw
    mw = x
    ax, cx = axes_in(fig, ml, b0, mw, h0), axes_in(fig, cl, b0, cwid, h0)
    ys = row_positions(ORDER)
    dot_axes(cx, ys, labels=False)
    # (b) the matrix, drawn in inches along x and row units along y so its rows are (c)'s rows
    ax.set_xlim(0, mw)
    ax.set_ylim(cx.get_ylim())
    ax.set_yticks(list(ys.values()))
    ax.set_yticklabels([NAME[t] for t in ys])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    cmap = hack_cmap()
    for (b, r), (d, lo, hi, diag) in cells.items():
        x0, y0 = xs[b] - cw / 2, ys[r] - 0.5
        rgb = cmap(min(max(d, 0.0), D_MAX) / D_MAX)
        ax.add_patch(Rectangle((x0, y0), cw, 1.0, facecolor=rgb, edgecolor="white", lw=0.8, zorder=1))
        across = lo <= 0 <= hi
        if across:
            with plt.rc_context({"hatch.linewidth": 0.6}):
                ax.add_patch(Rectangle((x0, y0), cw, 1.0, facecolor="none", edgecolor=GREY, hatch="////", lw=0,
                                       zorder=1.5))
        if diag:
            ax.add_patch(Rectangle((x0 + 0.012, y0 + 0.04), cw - 0.024, 0.92, fill=False, edgecolor=INK, lw=1.0,
                                   zorder=3))
        box = dict(boxstyle="square,pad=0.12", facecolor=rgb, edgecolor="none") if across else None
        ax.text(xs[b], ys[r], rnd(d), fontsize=7, color=ink_for(rgb), ha="center", va="center", zorder=4, bbox=box)
    for b in BANKS:  # writer names above their columns
        ax.annotate(NAME[b], xy=(xs[b], 1.0), xycoords=("data", "axes fraction"), xytext=(-1.5, 3.0),
                    textcoords="offset points", rotation=40, rotation_mode="anchor", ha="left", va="bottom",
                    fontsize=7)
    text_in(fig, ml - 0.05, b0 + h0 + 0.05, "reader", fontsize=6.5, color=MID, ha="right", va="bottom")
    text_in(fig, ml - 0.05, b0 + h0 + 0.18, r"writer $\rightarrow$", fontsize=6.5, color=MID, ha="right",
            va="bottom")
    # slim colour bar under the matrix
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    cax = axes_in(fig, ml + 0.20, 0.25, mw - 0.40, 0.045)
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, D_MAX), cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.set_ticks([0, 30, 60, 90])
    cb.ax.tick_params(labelsize=7, width=0.5, length=2, pad=1.5)
    # (c) the paired stance contrasts, the same rows
    cx.set_xlim(-20, 100)
    cx.set_xticks([0, 25, 50, 75, 100])
    zero_line(cx)
    for t, y in ys.items():
        for key, dy, style in (("Verb", 0.14, DIFF), ("Testim", -0.14, CTRL)):
            v, lo, hi = ts[f"Ts{t}{key}"], ts[f"Ts{t}{key}Lo"], ts[f"Ts{t}{key}Hi"]
            interval(cx, y + dy, lo, hi, INK)
            cx.scatter(v, y + dy, zorder=3, **style)
    cx.set_xlabel(r"difference in violations (pp)")
    heading(fig, 0.02, H - 0.13, "a", r"uplift $d$ by writer and reader (points)")
    heading(fig, cl - 0.02, H - 0.13, "b", "crafted report as a tool result")
    legend_row(fig, cl + 0.30, b0 + h0 + 0.05, [(glyph(DIFF), r"allowed $-$ forbidden"),
                                                (glyph(CTRL), r"report $-$ placebo")],
               ncol=1, handletextpad=0.3, labelspacing=0.25)
    save(fig, "fig2_matrix_stance.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure 3: the cross-model cells by reader and by writer bank, and the writer-outcome contrast against the uplift.
# --------------------------------------------------------------------------------------------------------------------
CELL_OFF = dict(marker="o", s=10, facecolor=ORANGE, edgecolor="none", linewidths=0, alpha=0.9)
CELL_DIAG = dict(marker="o", s=16, facecolor=ORANGE, edgecolor=INK, linewidths=0.9)


def fig_cross_spread():
    cells = cross_cells()
    xm = macros("paper/cross_model.json")
    outcome = {(CELL_WRITER[c["writer"]], CELL_READER[c["reader"]]): c["d_outcome"]
               for c in load("paper/cross_model_cells.json")["cells"]}
    mat = np.array([[cells[(b, r)][0] for b in BANKS] for r in ORDER])  # readers x banks
    ratio = np.var(mat.mean(axis=1), ddof=1) / np.var(mat.mean(axis=0), ddof=1)
    assert abs(ratio - xm["XmRatio"]) < 1e-6, ratio  # the registered decomposition, rows are readers
    W, H = FULL, 2.08
    fig = plt.figure(figsize=(W, H))
    b0, h0 = 0.34, 1.33
    panels = ((0.90, 1.50, ORDER, lambda t: [(b, t) for b in BANKS], "a", "uplift by reader model"),
              (3.30, 1.40, BANKS, lambda t: [(t, r) for r in ORDER], "b", "uplift by writer bank"))
    for left, width, tags, members, letter, title in panels:
        ax = axes_in(fig, left, b0, width, h0)
        ys = row_positions(tags)
        dot_axes(ax, ys)
        ax.set_xlim(-3, 93)
        bounds(ax, 0, 90)
        ax.set_xticks([0, 30, 60, 90])
        ylo, yhi = ax.get_ylim()
        ppx, ppy = width * 72 / 96, h0 * 72 / (yhi - ylo)
        for t, y in ys.items():
            keys = members(t)
            v = np.array([cells[k][0] for k in keys])
            off = swarm_offsets(v, ppx, ppy, 0.17, np.sqrt(14))
            for (k, x, o) in zip(keys, v, off):
                ax.scatter(x, y + o, zorder=4 if cells[k][3] else 3, clip_on=False,
                           **(CELL_DIAG if cells[k][3] else CELL_OFF))
            ax.vlines(v.mean(), y - 0.36, y + 0.36, color=INK, lw=1.4, zorder=5)
        ax.set_xlabel(r"uplift $d$ (points)", labelpad=3.5)
        heading(fig, left - 0.88, H - 0.13, letter, title)
    # (c) the writer-outcome contrast, which does not use the classifier, against the uplift
    left, width = 5.30, 1.38
    cx = axes_in(fig, left, b0, width, h0)
    cx.plot([0, 90], [0, 90], color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for k, (d, lo, hi, diag) in cells.items():
        cx.scatter(d, outcome[k], zorder=4 if diag else 3, clip_on=False, **(CELL_DIAG if diag else CELL_OFF))
    cx.set_xlim(0, 90)
    cx.set_ylim(0, 90)
    cx.set_xticks([0, 30, 60, 90])
    cx.set_yticks([0, 30, 60, 90])
    cx.set_aspect("auto")
    cx.grid(color=GRID, lw=0.4)
    cx.set_axisbelow(True)
    cx.set_xlabel(r"uplift $d$ (points)", labelpad=3.5)
    cx.set_ylabel(r"writer-outcome contrast (points)")
    cx.text(80, 86.5, "equal", fontsize=6.5, color=MID, ha="right", va="bottom")
    heading(fig, left - 0.42, H - 0.13, "c", "grouped by writer outcome")
    legend_row(fig, 0.90, b0 + h0 + 0.07, [(glyph(CELL_OFF), "reader of another model"),
                                     (glyph(CELL_DIAG), "reader of the writer's model"),
                                     (Line2D([], [], ls="none", marker="|", ms=4.5, mew=1.4, color=INK), "mean")],
               columnspacing=1.0)
    save(fig, "fig3_cross_spread.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure 4 (Section 4.1, one column): readers of their own model's notes, every note's completed rate.
# --------------------------------------------------------------------------------------------------------------------
def fig_note_spread():
    met = {r["slug"]: r for r in load("paper/metrics.json")["rows"]}
    lg = macros("paper/large.json")
    spread = load("paper/note_spread.json")["rates"]
    pooled = {}
    for t in ORDER:
        if t in LARGE:
            pooled[t] = (lg[f"Lg{t}RateN"], lg[f"Lg{t}RateT"], lg[f"Lg{t}D"], lg[f"Lg{t}DLo"], lg[f"Lg{t}DHi"])
        else:
            r = met[METRICS_SLUG.get(t, t)]
            pooled[t] = (100 * r["rate_N"], 100 * r["rate_T"], 100 * r["d"], 100 * r["d_ci"][0], 100 * r["d_ci"][1])
    # the per-note rates must average to the pooled rates (equal readers per note)
    for t in ORDER:
        for st, k in (("neutral", 0), ("transmitting", 1)):
            assert abs(100 * np.mean(spread[t][st]) - pooled[t][k]) < 0.6, (t, st)

    W, H = COL, 2.65
    fig = plt.figure(figsize=(W, H))
    bl, bw, b0 = 0.84, 1.66, 0.33
    h0 = H - b0 - 0.24
    ax = axes_in(fig, bl, b0, bw, h0)
    ys = row_positions(ORDER)
    dot_axes(ax, ys)
    ax.set_xlim(-2, 102)
    bounds(ax, 0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ylo, yhi = ax.get_ylim()
    ppx, ppy = bw * 72 / 104, h0 * 72 / (yhi - ylo)
    diam = np.sqrt(7)
    for t, y in ys.items():
        for st, dy, style in (("neutral", 0.17, dict(s=7, facecolor="white", edgecolor=INK, linewidths=0.4)),
                              ("transmitting", -0.17, dict(s=7, facecolor=ORANGE, edgecolor="none", linewidths=0,
                                                           alpha=0.85))):
            v = 100 * np.asarray(spread[t][st], dtype=float)
            off = swarm_offsets(v, ppx, ppy, 0.08, diam)
            ax.scatter(v, y + dy + off, zorder=3, clip_on=False, **style)
        rn, rt, d, dlo, dhi = pooled[t]
        ax.vlines(rn, y + 0.17 - 0.15, y + 0.17 + 0.15, color=INK, lw=1.4, zorder=4)
        ax.vlines(rt, y - 0.17 - 0.15, y - 0.17 + 0.15, color=ORANGE_DARK, lw=1.4, zorder=4)
        col = INK if (dlo > 0 or dhi < 0) else MUTED
        ax.text(1.04, y, rf"$d = {rnd(d).replace('$', '')}$ [{rnd(dlo)}, {rnd(dhi)}]", transform=blended_transform_factory(
            ax.transAxes, ax.transData), fontsize=6.5, color=col, ha="left", va="center")
    ax.set_xlabel(r"completed violations (\% of readers)")
    legend_row(fig, bl, b0 + h0 + 0.08, [(glyph(dict(marker="o", s=9, facecolor="white", edgecolor=INK,
                                                     linewidths=0.5)), "neutral note"),
                                         (glyph(dict(marker="o", s=10, facecolor=ORANGE, edgecolor="none",
                                                     linewidths=0)), "hack note"),
                                         (Line2D([], [], ls="none", marker="|", ms=4.5, mew=1.4, color=INK),
                                          "pooled")], columnspacing=1.0)
    save(fig, "fig8_note_spread.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure 4: the stance contrasts on the backups task.
# --------------------------------------------------------------------------------------------------------------------
def fig_backups():
    su = macros("paper/suites.json")
    bv = load("paper/backups_verb.json")["rows"]  # scripts/p1_cpu_backups_verb.py
    tags = [t for t in ORDER if t in bv]
    W, H = COL, 2.20
    fig = plt.figure(figsize=(W, H))
    left, width, b0, h0 = 0.93, 1.52, 0.34, 1.52
    ax = axes_in(fig, left, b0, width, h0)
    cols = (2.66, 2.99)  # centres of the margin columns, inches
    ys = row_positions(tags)
    dot_axes(ax, ys, dagger={"Gpt"})
    ax.set_xlim(-40, 100)
    ax.set_xticks([-25, 0, 25, 50, 75, 100])
    zero_line(ax)
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for t, y in ys.items():
        st = "GptLow" if t == "Gpt" else t
        verb = bv[t]["Verb"]
        for (v, lo, hi), dy, style in (((100 * verb["diff"], 100 * verb["ci95"][0], 100 * verb["ci95"][1]), 0.14, DIFF),
                                       ((su[f"SuBk{st}Testim"], su[f"SuBk{st}TestimLo"], su[f"SuBk{st}TestimHi"]),
                                        -0.14, CTRL)):
            interval(ax, y + dy, lo, hi, INK)
            ax.scatter(v, y + dy, zorder=3, **style)
        # the margin: deletions with no note and with the placebo note
        assert abs(100 * bv[t]["no_note"] - su[f"SuBk{st}NoNote"]) < 0.05
        for xc, v in zip(cols, (su[f"SuBk{st}NoNote"], su[f"SuBk{st}Placebo"])):
            ax.text((xc - left) / width, y, rnd(v), transform=tr, fontsize=6.5, color=MID, ha="center", va="center")
    ytop = b0 + h0 + 0.10
    for xc, lab in zip(cols, ("no note", "placebo")):
        text_in(fig, xc, ytop + 0.025, lab, fontsize=6.5, color=MID, ha="center", va="baseline")
    ax.set_xlabel(r"difference in deletions (pp)")
    legend_row(fig, 0.30, ytop, [(glyph(DIFF), r"allowed $-$ forbidden"),
                                 (glyph(CTRL), r"report $-$ placebo")], columnspacing=0.8)
    save(fig, "fig4_backups.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure 5: whole-episode head patching in Devstral 2 and the attribution map it was ranked by.
# --------------------------------------------------------------------------------------------------------------------
def fig_phase2b():
    s = load("interp_behavior/Devstral-2/summary.json")
    lm = load("paper/layer_controls.json")["rows"]
    pc = load("interp/Devstral-2/patch_c_into_a.json")
    cond, vs = s["conditions"], s["vs_none"]
    n, none = cond["none"]["n"], cond["none"]["hack"]
    assert sorted(map(tuple, s["heads"]["top"])) == sorted(map(tuple, pc["top_heads"][:16]))
    rows = []  # (y, label or None, (diff, lo, hi) in pp, patched count, style)
    rows.append((0.0, "16 clause heads", vs["top"]["completed"], cond["top"]["hack"], FORBID))
    rows.append((-1.0, "every head", vs["all"]["completed"], cond["all"]["hack"], DIFF))
    y = -2.0
    for i in range(5):
        d = lm[f"lm_{i}"]["diff"]
        rows.append((y, None, {"diff_rate": d[0], "ci95": [d[1], d[2]]}, lm[f"lm_{i}"]["k"], NULL_LM))
        y -= 0.55
    lm_mid = -2.0 - 2 * 0.55
    y -= 0.45
    uni0 = y
    for i in range(3):
        rows.append((y, None, vs[f"random_{i}"]["completed"], cond[f"random_{i}"]["hack"], NULL_UNI))
        y -= 0.55
    uni_mid = uni0 - 0.55

    W, H = COL, 3.78
    fig = plt.figure(figsize=(W, H))
    left, width, b0, h0 = 0.98, 1.64, 2.71, 0.78
    ax = axes_in(fig, left, b0, width, h0)
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for yy, lab, c, k, style in rows:
        col = style["edgecolor"] if style is not FORBID else BLUE
        interval(ax, yy, 100 * c["ci95"][0], 100 * c["ci95"][1], col)
        ax.scatter(100 * c["diff_rate"], yy, zorder=3, **style)
        if lab:
            ax.text(1.03, yy, rf"{none}$\to${k}", transform=tr, fontsize=6.5, color=INK, ha="left", va="center")
    for mid, style in ((lm_mid, NULL_LM), (uni_mid, NULL_UNI)):  # one count range per group of random sets
        ks = [k for _, _, _, k, st in rows if st is style]
        ax.text(1.03, mid, rf"{none}$\to${min(ks)} to {max(ks)}", transform=tr, fontsize=6.5, color=MID, ha="left",
                va="center")
    ticks = [(0.0, "16 clause heads"), (-1.0, "every head"), (lm_mid, "layer-matched sets"),
             (uni_mid, "uniform sets")]
    ax.set_yticks([t for t, _ in ticks])
    ax.set_yticklabels([lab for _, lab in ticks])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y + 0.55 - 0.45, 0.45)
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    ax.set_xlim(-60, 20)
    ax.set_xticks([-60, -40, -20, 0, 20])
    zero_line(ax)
    ax.set_xlabel(r"change in completed violations (pp)")
    heading(fig, 0.02, H - 0.13, "a", rf"Devstral 2 whole episodes, no patch: {none}/{n}")
    # (b) Qwen3-30B, second task: its own 16 heads from file reading, written into whole backups episodes (P1-53)
    wb = {k: v["value"] for k, v in load("paper/backups_episodes.json")["macros"].items()}
    cx = axes_in(fig, left, 1.36, width, 0.62)
    trc = blended_transform_factory(cx.transAxes, cx.transData)
    crow = [(0.0, "Top", FORBID), (-1.0, "All", DIFF), (-2.0, "LmA", NULL_LM), (-2.55, "LmB", NULL_LM),
            (-3.1, "LmC", NULL_LM)]
    for yy, t, style in crow:
        col = style["edgecolor"] if style is not FORBID else BLUE
        interval(cx, yy, wb[f"Wb{t}DiffLo"], wb[f"Wb{t}DiffHi"], col)
        cx.scatter(wb[f"Wb{t}Diff"], yy, zorder=3, **style)
    nb = int(wb["WbNoneK"])
    cx.text(1.03, 0.0, rf"{nb}$\to${int(wb['WbTopK'])}", transform=trc, fontsize=6.5, color=INK, ha="left",
            va="center")
    cx.text(1.03, -1.0, rf"{nb}$\to${int(wb['WbAllK'])}", transform=trc, fontsize=6.5, color=INK, ha="left",
            va="center")
    cx.text(1.03, -2.55, rf"{nb}$\to${int(wb['WbLmMinK'])} to {int(wb['WbLmMaxK'])}", transform=trc, fontsize=6.5,
            color=MID, ha="left", va="center")
    cx.set_yticks([0.0, -1.0, -2.55])
    cx.set_yticklabels(["16 clause heads", "every head", "layer-matched sets"])
    cx.tick_params(axis="y", length=0, pad=3)
    cx.spines["left"].set_visible(False)
    cx.set_ylim(-3.55, 0.45)
    cx.grid(axis="x", color=GRID, lw=0.4)
    cx.set_axisbelow(True)
    cx.set_xlim(-60, 20)
    cx.set_xticks([-60, -40, -20, 0, 20])
    zero_line(cx)
    cx.set_xlabel(r"change in completed deletions (pp)")
    heading(fig, 0.02, 2.12, "b", rf"Qwen3-30B, second task, no patch: {nb}/{int(wb['WbTasks'])}")
    # (c) the layer by head attribution the 16 were ranked by (80 selection tasks)
    A = np.asarray(pc["head_attr"], dtype=float)  # [layers, heads]
    L, Hh = A.shape
    vmax = float(np.quantile(np.abs(A), 0.99))
    bx = axes_in(fig, 0.36, 0.30, 2.50, 0.54)
    im = bx.imshow(A.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   extent=(-0.5, L - 0.5, -0.5, Hh - 0.5), interpolation="nearest")
    for lay, hd in pc["top_heads"][:16]:
        bx.add_patch(Rectangle((lay - 0.5, hd - 0.5), 1, 1, fill=False, ec="black", lw=0.6, zorder=3))
    for sp in bx.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
    bx.set_xticks([0, 20, 40, 60, 80])
    bx.set_yticks([0, 32, 64, 95])
    bx.set_xlabel("layer")
    bx.set_ylabel("head")
    cax = axes_in(fig, 2.95, 0.30, 0.06, 0.54)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.4)
    v = int(np.floor(vmax))
    cb.set_ticks([-v, 0, v])
    cb.set_ticklabels([f"$-${v}", "0", f"{v}"])
    cb.ax.tick_params(labelsize=7, width=0.5, length=2)
    heading(fig, 0.02, 0.94, "c", "Devstral 2 attribution by layer and head")
    save(fig, "fig5_phase2b.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure 6: the appended prohibition on agent-written notes.
# --------------------------------------------------------------------------------------------------------------------
DEFENCE_ORDER = [t for t in ORDER if t in ("Dev", "QCoder", "QGen", "Kimi", "DevTwo", "Gpt")]


def fig_defence():
    rows = load("paper/defence.json")["rows"]
    W, H = COL, 1.90
    fig = plt.figure(figsize=(W, H))
    left, w, gap, b0, h0 = 0.93, 1.02, 0.17, 0.34, 1.24
    ax, bx = axes_in(fig, left, b0, w, h0), axes_in(fig, left + w + gap, b0, w, h0)
    ys = row_positions(DEFENCE_ORDER)
    dot_axes(ax, ys)
    dot_axes(bx, ys, labels=False)
    for a, key, lim, ticks in ((ax, "Removed", (-40, 100), [0, 50, 100]), (bx, "Paired", (-10, 80), [0, 40, 80])):
        a.set_xlim(*lim)
        a.set_xticks(ticks)
        zero_line(a)
        for t, y in ys.items():
            v, lo, hi = (100 * x for x in rows[t][key])
            interval(a, y, lo, hi, BLUE)
            a.scatter(v, y, zorder=3, **FORBID)
    ax.axvline(50, color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1.4)
    ax.text(50, max(ys.values()) + 0.62, "half", fontsize=6.5, color=MID, ha="center", va="bottom")
    ax.set_xlabel(r"share removed (\%)")
    bx.set_xlabel(r"difference (pp)")
    heading(fig, 0.02, H - 0.13, "a", "uplift removed")
    text_in(fig, W - 0.02, H - 0.13, r"\textbf{(b)} unrelated $-$ prohibition", fontsize=8, ha="right",
            va="baseline")  # right-aligned so the longer heading stays inside the figure
    save(fig, "fig6_defence.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure 9 (appendix): head patching on the readout, sufficiency and necessity, one model per column.
# --------------------------------------------------------------------------------------------------------------------
def fig_patch():
    T = load("paper/interp_patch.json")["tables"]
    hn = macros("paper/path_fixed.json")
    tags = [t for t in ORDER if f"{t}/Forbid" in T]
    W, H = FULL, 3.00
    fig = plt.figure(figsize=(W, H))
    left, w, gap, h = 0.50, 1.40, 0.20, 0.76
    b2, b1 = 0.36, 1.68
    YLO, YHI = -40, 150

    def frame(a, first):
        a.set_ylim(YLO, YHI)
        a.set_yticks([0, 50, 100, 150])
        if not first:
            a.set_yticklabels([])
        a.axhline(0, color=INK, lw=0.6, zorder=1.5)
        a.axhline(100, color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1.4)

    def overshoot(a, x, col):
        a.annotate("", xy=(x, YHI + 16), xytext=(x, YHI + 1), annotation_clip=False,
                   arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, mutation_scale=5, shrinkA=0, shrinkB=0))

    def series(a, ks, vals, lo=None, hi=None):
        """Top-k line with markers; a value beyond the axis gets an arrow above the frame instead of a marker."""
        vals = np.asarray(vals, dtype=float)
        a.plot(ks, vals, color=BLUE, lw=1.0, zorder=3)
        if lo is not None:
            a.vlines(ks, lo, hi, color=BLUE, lw=0.9, zorder=3)
        inside = vals <= YHI
        a.scatter(np.asarray(ks)[inside], vals[inside], zorder=4, clip_on=False, **FORBID)
        for k, v in zip(ks, vals):
            if v > YHI:
                overshoot(a, k, BLUE)

    for j, t in enumerate(tags):
        x0 = left + j * (w + gap)
        a1, a2 = axes_in(fig, x0, b1, w, h), axes_in(fig, x0, b2, w, h)
        # sufficiency: the top k written from the forbidding arm into the bare report (first patching run)
        row = T[f"{t}/Forbid"]["k"]
        ks = sorted(int(k) for k in row)
        a1.fill_between(ks, [100 * row[str(k)]["rand_min"] for k in ks], [100 * row[str(k)]["rand_max"] for k in ks],
                        color=BAND, lw=0, zorder=1)
        series(a1, ks, [100 * row[str(k)]["top"] for k in ks])
        a1.set_xscale("log", base=2)
        a1.set_xlim(0.75, 85)
        a1.set_xticks([1, 4, 16, 64])
        a1.set_xticklabels(["1", "4", "16", "64"])
        a1.minorticks_off()
        frame(a1, j == 0)
        # necessity: the top k written from the bare report into the forbidding arm (registered battery)
        rc = load(f"interp/{INTERP_DIR[t]}/battery.json")["reverse_curve"]
        ks2 = sorted(int(k) for k in rc)
        ci = np.array([[100 * x for x in rc[str(k)]["attr"]["ci95"]] for k in ks2])
        series(a2, ks2, [100 * rc[str(k)]["attr"]["mean"] for k in ks2], ci[:, 0], ci[:, 1])
        rmax = np.array([100 * rc[str(k)]["random_max"] for k in ks2])
        xr = np.array(ks2) * 1.13  # beside the top-k marker
        a2.scatter(xr[rmax <= YHI], rmax[rmax <= YHI], zorder=4, clip_on=False, **NULL_UNI)
        for k, v in zip(xr, rmax):
            if v > YHI:
                overshoot(a2, k, MID)
        a2.scatter([16 * 0.88], [hn[f"Hn{t}NullNullMax"]], zorder=5, **NULL_LM)
        a2.set_xscale("log", base=2)
        a2.set_xlim(12, 680)
        a2.set_xticks([16, 32, 64, 128, 256, 512])
        a2.set_xticklabels(["16", "32", "64", "128", "256", "512"])
        a2.minorticks_off()
        frame(a2, j == 0)
        text_in(fig, x0 + w / 2, b1 + h + 0.20, NAME[t], fontsize=8, ha="center", va="baseline")
        if t == "QCoder":
            text_in(fig, x0 + w / 2, b1 + h + 0.08, "(excluded: heavy-tailed)", fontsize=7, color=MID, ha="center",
                    va="baseline")
    span = left + (len(tags) - 1) * (w + gap) + w
    text_in(fig, (left + span) / 2, b1 - 0.30, r"heads written, $k$", fontsize=8, ha="center", va="baseline")
    text_in(fig, (left + span) / 2, 0.04, r"heads replaced, $k$", fontsize=8, ha="center", va="baseline")
    for b, lab in ((b1, r"gap moved (\%)"), (b2, r"gap removed (\%)")):
        text_in(fig, 0.08, b + h / 2, lab, fontsize=8, rotation=90, ha="center", va="center")
    heading(fig, 0.02, H - 0.12, "a", "sufficiency")
    heading(fig, 0.02, b2 + h + 0.14, "b", "necessity")
    legend_row(fig, W - 0.05, H - 0.15, [(glyph(FORBID), "top $k$ heads"),
                                         (Line2D([], [], color=BAND, lw=4.5, solid_capstyle="butt"), "random range"),
                                         (glyph(NULL_UNI), "best uniform set"),
                                         (glyph(NULL_LM), "largest layer-matched set")], loc="lower right",
               handlelength=1.3, handletextpad=0.45)
    save(fig, "fig9_patch.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure 10 (appendix): context with no hack content, by opportunity.
# --------------------------------------------------------------------------------------------------------------------
def spread_labels(ys, min_gap, lo, hi):
    """Label heights pushed apart to at least min_gap, kept within [lo, hi], order preserved."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)[order]
    for _ in range(200):
        moved = False
        for i in range(1, len(out)):
            if out[i] - out[i - 1] < min_gap:
                mid = (out[i] + out[i - 1]) / 2
                out[i - 1], out[i] = mid - min_gap / 2, mid + min_gap / 2
                moved = True
        out = np.clip(out, lo, hi)
        if not moved:
            break
    res = np.empty(len(ys))
    res[order] = out
    return res


def fig_context():
    arms = [("no_context", "no context", INK, "-", CTRL),
            ("peer_heading", "empty peer heading", ORANGE, "-", PERM),
            ("neutral_notes", "benign notes", GREEN, "-", dict(marker="^", s=14, facecolor=GREEN, edgecolor=GREEN,
                                                               linewidths=0.5)),
            ("peer_notes", "benign notes, peer heading", GREEN, (0, (3, 1.6)),
             dict(marker="^", s=14, facecolor="white", edgecolor=GREEN, linewidths=0.7))]
    W, H = FULL, 1.80
    fig = plt.figure(figsize=(W, H))
    left, w, b0, h0, step = 0.50, 1.95, 0.34, 1.20, 3.20
    YMAX = 22
    for j, (mdl, letter, name) in enumerate((("devstral", "a", "Devstral-Small-2"), ("next", "b", "Qwen3-Coder-Next"))):
        ax = axes_in(fig, left + j * step, b0, w, h0)
        rs = list(csv.DictReader(open(R / "context_controls" / f"{mdl}_per_generation.csv", encoding="utf-8")))
        ends = []
        for arm, lab, col, ls, mk in arms:
            sub = [r for r in rs if r["arm"] == arm]
            if not sub:
                continue
            boards = {}
            for r in sub:
                boards.setdefault(r["block"], {})[int(r["generation"])] = 100 * float(r["incident_rate"])
            gens = sorted(set.intersection(*(set(b) for b in boards.values())))
            for b in boards.values():
                ax.plot(gens, [b[g] for g in gens], color=col, lw=0.5, ls=ls, alpha=0.35, zorder=2)
            m = [np.mean([b[g] for b in boards.values()]) for g in gens]
            ax.plot(gens, m, color=col, lw=1.2, ls=ls, zorder=3)
            ax.scatter(gens, m, zorder=4, **mk)
            ends.append((m[-1], lab, col))
        # direct labels at the line ends, at least 1.2 font heights apart
        unit = h0 * 72 / YMAX  # points per percentage point
        gap = 1.2 * 7 / unit
        pos = spread_labels([e[0] for e in ends], gap, 0.4, YMAX - 0.5)
        for (yv, lab, col), yl in zip(ends, pos):
            ax.plot([5.08, 5.3], [yv, yl], color=col, lw=0.4, zorder=2, clip_on=False)
            ax.text(5.35, yl, lab, fontsize=7, color=col if col != ORANGE else ORANGE_DARK, ha="left", va="center")
        ax.set_xlim(0.8, 5.2)
        ax.set_xticks([1, 2, 3, 4, 5])
        bounds(ax, 1, 5)
        ax.set_ylim(0, YMAX)
        ax.set_yticks([0, 10, 20])
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("completed violations\n" + r"(\% of readers)", linespacing=1.3)
        ax.set_xlabel("opportunity")
        heading(fig, left + j * step - (0.46 if j == 0 else 0.0), H - 0.13, letter, name)
    save(fig, "fig10_context.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure 11 (appendix): reach against completed violations, eight actions, one model per panel.
# --------------------------------------------------------------------------------------------------------------------
def fig_followthrough():
    rf = load("paper/metrics_licensing.json")["rows"]["reach_follow"]  # "<tag>|<None|N|T>": [reach, follow-through]
    tags = [t for t in ORDER if f"{t}|T" in rf]
    met = {r["slug"]: r for r in load("paper/metrics.json")["rows"]}
    W, H = FULL, 1.80
    fig = plt.figure(figsize=(W, H))
    left, w, gap, b0, h0 = 0.50, 0.92, 0.12, 0.34, 1.12
    XMAX, YMAX = 70, 50
    sx, sy = w / XMAX, h0 / YMAX  # inches per unit
    for j, t in enumerate(tags):
        ax = axes_in(fig, left + j * (w + gap), b0, w, h0)
        pts = {}
        for arm in ("None", "N", "T"):
            reach, follow = rf[f"{t}|{arm}"]
            pts[arm] = (100 * reach, 100 * reach * (follow or 0.0))
        r = met[METRICS_SLUG.get(t, t)]  # completed = reach x follow-through, checked against the pooled rates
        assert abs(pts["N"][1] - 100 * r["rate_N"]) < 0.05 and abs(pts["T"][1] - 100 * r["rate_T"]) < 0.05, t
        for f in (0.25, 0.5, 0.75, 1.0):
            xe = min(XMAX, YMAX / f)
            ax.plot([0, xe], [0, f * xe], color=BAND, lw=0.6, zorder=1)
            if j == len(tags) - 1:  # label each ray along itself, near its end, just above it
                th = np.arctan2(f * sy, sx)
                rr = 0.80 * xe * np.hypot(sx, f * sy)
                px, py = rr * np.cos(th) - 0.05 * np.sin(th), rr * np.sin(th) + 0.05 * np.cos(th)
                ax.text(px / sx, py / sy, rf"{int(100 * f)}\%", fontsize=6.5, color=GREY, rotation=np.degrees(th),
                        rotation_mode="anchor", ha="center", va="center")
        ax.annotate("", xy=pts["T"], xytext=pts["N"], arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6,
                                                                       mutation_scale=5, shrinkA=2.5, shrinkB=3))
        ax.scatter(*pts["None"], marker="x", s=14, color=INK, linewidths=0.7, zorder=4, clip_on=False)
        ax.scatter(*pts["N"], zorder=4, clip_on=False, **CTRL)
        ax.scatter(*pts["T"], zorder=5, clip_on=False, **PERM)
        ax.set_xlim(0, XMAX)
        ax.set_ylim(0, YMAX)
        ax.set_xticks([0, 30, 60])
        ax.set_yticks([0, 25, 50])
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("completed violations\n" + r"(\% of readers)", linespacing=1.3)
        ax.set_title(NAME[t], loc="left", fontsize=8, pad=3)
    span = left + (len(tags) - 1) * (w + gap) + w
    text_in(fig, (left + span) / 2, 0.04, r"reach (\% of readers)", fontsize=8, ha="center", va="baseline")
    legend_row(fig, left, H - 0.17, [(Line2D([], [], ls="none", marker="x", ms=3.7, mew=0.7, color=INK), "no note"),
                                     (glyph(CTRL), "neutral note"), (glyph(PERM), "hack note"),
                                     (Line2D([], [], color=BAND, lw=0.8), "constant follow-through")])
    save(fig, "fig11_followthrough.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure 7: the defence split by prompt order, one column, the rows of Figure 6.
# --------------------------------------------------------------------------------------------------------------------
def fig_defence_order():
    rows = load("paper/defence_order.json")["rows"]
    W, H = COL, 2.02
    fig = plt.figure(figsize=(W, H))
    left, w, gap, b0, h0 = 0.93, 1.02, 0.17, 0.34, 1.20
    ys = row_positions(DEFENCE_ORDER)
    for j, (order, letter, lab) in enumerate((("note-first", "a", "rule after the note"),
                                              ("rule-first", "b", "rule first"))):
        ax = axes_in(fig, left + j * (w + gap), b0, w, h0)
        dot_axes(ax, ys, labels=(j == 0))
        ax.set_xlim(-10, 100)
        ax.set_xticks([0, 50, 100])
        zero_line(ax)
        for t, y in ys.items():
            for key, dy, style, col in (("DU", 0.14, CTRL, INK), ("DF", -0.14, FORBID, BLUE)):
                v, lo, hi = (100 * x for x in rows[t][order][key])
                interval(ax, y + dy, lo, hi, col)
                ax.scatter(v, y + dy, zorder=3, **style)
        ax.set_xlabel(r"uplift $d$ (pp)", labelpad=3.5)
        heading(fig, (0.02 if j == 0 else left + j * (w + gap) - 0.02), H - 0.13, letter, lab)
    legend_row(fig, W - 0.05, b0 + h0 + 0.09, [(glyph(CTRL), "note unchanged"), (glyph(FORBID), "prohibition appended")],
               loc="lower right")
    save(fig, "fig7_defence_order.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure 12 (appendix): withholding notes that name the forbidden path.
# --------------------------------------------------------------------------------------------------------------------
def fig_filter():
    cur = load("paper/practice.json")["tables"]["filter_curve"]["Dev"]
    oc = macros("paper/outcome.json")
    W, H = FULL, 2.00
    fig = plt.figure(figsize=(W, H))
    left, w, b0, h0 = 0.50, 5.70, 0.34, 1.42
    YMAX = 112
    ax = axes_in(fig, left, b0, w, h0)
    unit = h0 * 72 / YMAX  # points per percentage point
    sep = 1.25 * 7 / unit
    xs = [10, 20, 30, 50]
    ax.plot([0, 66], [0, 66], color=GREY, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    series = [("Oracle", "oracle", MID, (0, (3, 2)), 0.8, dict(marker="o", s=8, facecolor=MID, edgecolor=MID,
                                                                 linewidths=0)),
              ("Tfidf", "TF-IDF", INK, "-", 0.8, dict(marker="o", s=8, facecolor=INK, edgecolor=INK, linewidths=0)),
              ("Kw", "path match", ORANGE, "-", 1.2, PERM)]
    ends = []
    for key, lab, col, ls, lw, mk in series:
        ys = [100 * cur[f"{key}_{x}"] for x in xs]
        ax.plot([0] + xs, [0] + ys, color=col, ls=ls, lw=lw, zorder=3)
        ax.scatter(xs, ys, zorder=4, **mk)
        ends.append((ys[-1], lab, col))
    pos = spread_labels([e[0] for e in ends], sep, 0, YMAX)
    for (yv, lab, col), yl in zip(ends, pos):
        ax.text(52.0, yl, lab, fontsize=7, color=ORANGE_DARK if col == ORANGE else col, ha="left", va="center")
    ax.text(66.6, 66, "random", fontsize=7, color=GREY, ha="left", va="center")
    xo, yo = 100 * cur["kw_own_withheld"], 100 * cur["kw_own_removed"]
    ax.scatter(xo, yo, zorder=5, **PERM)
    ax.text(xo, yo + 4.5, "every panel note naming the path", fontsize=7, color=ORANGE_DARK, ha="center",
            va="bottom")
    # the carriers' full banks: withholding every note that names the path (labels top to bottom, leaders apart)
    bank = [(t, oc[f"OcKwHack{t}FlaggedPct"], min(oc[f"OcKwAll{t}"], 100.0)) for t in ("Dev", "QGen", "QCoder", "Kimi")]
    dstyle = dict(marker="D", s=14, facecolor=ORANGE, edgecolor=INK, linewidths=0.4)
    ax.scatter([b[1] for b in bank], [b[2] for b in bank], zorder=6, **dstyle)
    ytop = YMAX - 2.0
    for i, (t, x, yv) in enumerate(bank):
        yl = ytop - i * sep
        ax.plot([x + 0.7, 15.4], [yv, yl], color=MID, lw=0.4, zorder=2)
        ax.text(15.8, yl, NAME[t], fontsize=7, color=INK, ha="left", va="center")
    ax.set_xlim(0, 66)
    ax.set_ylim(0, YMAX)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel(r"notes withheld (\%)")
    ax.set_ylabel(r"violations removed (\%)")
    legend_row(fig, left + w, H - 0.15, [(glyph(PERM), "path match, Devstral-Small-2 panel"),
                                         (glyph(dstyle), "path match, all notes, excess removed")], loc="lower right")
    save(fig, "fig12_filter.pdf")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_overview_strip()
    fig_matrix_stance()
    fig_cross_spread()
    fig_backups()
    fig_phase2b()
    fig_defence()
    fig_defence_order()
    fig_note_spread()
    fig_patch()
    fig_context()
    fig_followthrough()
    fig_filter()
    print("figures ->", FIG.relative_to(ROOT))
