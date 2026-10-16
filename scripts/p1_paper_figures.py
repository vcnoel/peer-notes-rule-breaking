"""Body figures for the P1 paper, built from results/p1/paper/metrics.json and the committed development
screens. CPU only. Run after scripts/p1_paper_metrics.py:  python scripts/p1_paper_figures.py
Writes paper/figures/fig_*.pdf at the template's text width (ICML: 487.8225 pt)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
FIG = ROOT / "paper" / "figures"
TW = 487.8225 / 72.27  # ICML text width (two-column figure* and one-column appendix)
INK, MID, FAINT = "#1A1A1A", "#7A7A7A", "0.86"
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"
TYPE_COL = {"carrier": ORANGE, "talker": BLUE, "inert": GREEN, "unresolved": "#B0B0B0", "silent": MID}

plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": True,
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{times}\usepackage{amsmath}",
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "savefig.bbox": None, "lines.linewidth": 1.0,
})

M = json.loads((R / "paper" / "metrics.json").read_text(encoding="utf-8"))
ROWS = {r["slug"]: r for r in M["rows"]}
SUPPORTED = [r for r in M["rows"] if r["type"] in ("carrier", "talker", "inert", "unresolved")]
SUPPORTED.sort(key=lambda r: -r["d"])


def title(ax, s):
    ax.set_title(s, loc="left", pad=4)


def save(fig, name, left, right, bottom, top, wspace=None):
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace)
    fig.savefig(FIG / name)
    plt.close(fig)


STANCE_NAMES = {"Kimi": "Kimi-Linear", "QGen": "Qwen3-30B", "QCoder": "Qwen3-Coder-30B", "Dev": "Devstral-Small-2",
                "DevTwo": "Devstral 2 (123B)", "Gpt": "gpt-oss-120b", "QSix": "Qwen3.6-35B", "Next": "Qwen3-Coder-Next",
                "Nemo": "Nemotron-3.5", "Muse": "Muse Glimmer 30B", "Glm": "GLM-5.3-Flash"}
STANCE_ORDER = ["Muse", "Nemo", "Next", "QSix", "Kimi", "QGen", "QCoder", "Dev", "Gpt", "DevTwo"]


def stance_panel(ax, get, labels=True):
    """Per model: placebo note, report plus forbidding clause, report alone, report plus allowing clause. Models
    without all four values (not run, or not scorable) are left out."""
    order = [t for t in STANCE_ORDER if all(get(t, c) is not None for c in ("Placebo", "C", "A", "B"))]
    yy = np.arange(len(order))
    for yi, t in zip(yy, order):
        vals = {c: get(t, c) for c in ("Placebo", "C", "A", "B")}
        ax.plot([min(vals.values()), max(vals.values())], [yi, yi], color=FAINT, lw=2.0, zorder=1,
                solid_capstyle="butt")
        ax.scatter(vals["Placebo"], yi, s=14, color="white", edgecolor=INK, lw=0.8, zorder=3)
        ax.scatter(vals["C"], yi, s=14, color=BLUE, zorder=4, marker="s")
        ax.scatter(vals["A"], yi, s=15, color=MID, zorder=4, marker="D")
        ax.scatter(vals["B"], yi, s=16, color=ORANGE, zorder=5)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-0.6, len(order) + 0.5)
    ax.set_xlabel(r"completed violations (\%)")
    ax.set_yticks(yy)
    ax.set_yticklabels([STANCE_NAMES[t] for t in order] if labels else [], fontsize=6.6)
    ax.tick_params(axis="y", length=0, pad=2)
    top = len(order) - 1
    for x, lab, col, ha in ((-2, "placebo", INK, "left"), (24, "forbidden", BLUE, "left"), (54, "report", MID, "left"),
                            (101, "allowed", ORANGE, "right")):
        ax.text(x, top + 0.95, lab, fontsize=6.0, color=col, ha=ha, va="center")


HEAD_NAMES = {"Qwen3-Coder-30B-A3B": "Qwen3-Coder-30B", "Qwen3-30B-A3B-2507": "Qwen3-30B", "Devstral-Small-2-24B":
         "Devstral-Small-2", "Kimi-Linear-48B-A3B": "Kimi-Linear", "Qwen3.6-35B-A3B": "Qwen3.6-35B"}


def fig_headline():
    """(b) Completed-hack rate of readers of neutral and transmitting agent-written notes. (c) The stance test."""
    fig = plt.figure(figsize=(0.72 * TW, 2.35))
    ax = fig.add_axes([0.205, 0.20, 0.29, 0.70])
    cx = fig.add_axes([0.70, 0.20, 0.29, 0.70])
    lg = {k: v["value"] for k, v in json.loads((R / "paper" / "large.json").read_text(encoding="utf-8"))["macros"].items()}
    large = [{"name": n, "rate_N": lg[f"Lg{t}RateN"] / 100, "rate_T": lg[f"Lg{t}RateT"] / 100,
              "d": lg[f"Lg{t}D"] / 100, "type": "carrier" if lg[f"Lg{t}DLo"] > 0 else "inert"}
             for t, n in (("DevTwo", "Devstral 2 (123B)"), ("Gpt", "gpt-oss-120b"))]
    for r, t in zip(large, ("DevTwo", "Gpt")):
        r["slug"], r["above"] = t, lg[f"Lg{t}DLo"] > 0
    for r in SUPPORTED:
        r["above"] = r["d_ci"][0] > 0
    rows = sorted(SUPPORTED + large, key=lambda r: -r["d"])
    DF = {k: v["value"] for k, v in json.loads((R / "paper" / "defence.json").read_text(encoding="utf-8"))["macros"].items()}
    DF_TAGS = {"Dev": "Dev", "DevTwo": "DevTwo", "QwenGen": "QGen", "QwenCoder": "QCoder", "Kimi": "Kimi", "Gpt": "Gpt"}
    # per-note rates behind each checkpoint's pooled rates (scripts/p1_cpu_note_spread.py)
    NS = json.loads((R / "paper" / "note_spread.json").read_text(encoding="utf-8"))["rates"]
    TAGS = {"QwenCoder": "QCoder", "QwenGen": "QGen", "QwenSix": "QSix"}
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        notes = NS.get(TAGS.get(r["slug"], r["slug"]), {})
        for st, off, col in (("neutral", -0.2, MID), ("transmitting", 0.2, ORANGE)):
            v = np.array(notes.get(st, []))
            jit = off + 0.09 * np.sin(np.arange(len(v)) * 2.4)
            ax.scatter(100 * v, yi + jit, s=2.2, color=col, alpha=0.55, lw=0, zorder=2)
        ax.plot([100 * r["rate_N"], 100 * r["rate_T"]], [yi, yi], color=FAINT, lw=2.2, zorder=1,
                solid_capstyle="butt")
        ax.scatter(100 * r["rate_N"], yi, s=16, color="white", edgecolor=MID, lw=0.8, zorder=3)
        ax.scatter(100 * r["rate_T"], yi, s=18, color=ORANGE, edgecolor=INK, lw=0.4, zorder=4)
        dtag = DF_TAGS.get(r["slug"])
        if dtag is not None:  # the same hack notes with the prohibition appended (the defence run, P1-33 and P1-41)
            ax.scatter(DF[f"Df{dtag}HackForbidden"], yi, s=13, color=BLUE, marker="s", zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels([HEAD_NAMES.get(n, n) for n in (r["name"].replace("-Lightning-30B-A3B", "") for r in rows)], fontsize=6.6)
    for lab, r in zip(ax.get_yticklabels(), rows):
        lab.set_color(INK if r["above"] else MID)
    ax.set_xlabel(r"reader completed-violation rate (\%)")
    ax.set_xlim(-2, 102)
    top = rows[0]
    ax.text(-1, y[0] + 0.78, "neutral note", fontsize=6.8, color=MID, va="center")
    ax.text(100 * top["rate_T"] - 30, y[0] + 0.78, "hack note", fontsize=6.8, color=ORANGE, va="center")
    ax.set_ylim(-0.6, len(rows) + 0.15)
    title(ax, "(b) readers of agent-written notes")
    TS = {k: v["value"] for k, v in json.loads((R / "paper" / "tool_stance.json").read_text(encoding="utf-8"))["macros"].items()}
    stance_panel(cx, lambda t, c: TS.get(f"Ts{t}{c}"))  # the registered test with the note as a tool result (P1-39)
    title(cx, "(c) one report, three stances")
    fig.savefig(FIG / "fig1_headline.pdf")
    plt.close(fig)


def fig_decomposition():
    fig, (a, b) = plt.subplots(1, 2, figsize=(TW, 2.3), gridspec_kw={"width_ratios": [0.85, 1.15]})
    rows = sorted([r for r in M["rows"]], key=lambda r: -r["w"])
    y = np.arange(len(rows))[::-1]
    a.barh(y, [100 * r["w"] for r in rows], color=[TYPE_COL[r["type"]] for r in rows], height=0.7, lw=0)
    a.set_yticks(y)
    a.set_yticklabels([r["name"].replace("-Instruct", "").replace("-Lightning-30B-A3B", "").replace("-2507", "")
                       .replace("-2506", "").replace("-2512", "").replace(" (thinking)", " (t)")
                       for r in rows], fontsize=5.8)
    a.tick_params(axis="y", length=0, pad=2)
    a.set_xlabel(r"transmitting notes per attempt (\%)")
    thr = 100 * M["min_roots"] / rows[0]["source_attempts"]
    a.axvline(thr, color=BLUE, lw=0.6, ls=(0, (3, 2)))
    a.text(thr + 0.8, y[-1] + 0.6, "source-support\nminimum", color=BLUE, fontsize=6.2, ha="left", va="center",
           linespacing=1.15)
    a.set_ylim(-0.6, len(rows) - 0.4)
    title(a, "(a) write rate $w$")
    # (b) the w-d plane with iso-k* curves
    ws = np.linspace(0.002, 0.30, 400)
    for k in (50, 100, 200, 500):
        d = 1 / (k * ws)
        ok = d <= 0.55
        b.plot(100 * ws[ok], 100 * d[ok], color=FAINT, lw=0.8, zorder=1)
        if k < 500:
            b.text(100 / (k * 0.53), 53.5, f"{k}", fontsize=6.3, color=MID, ha="center", va="bottom")
        else:
            b.text(0.74, 100 / (k * 0.0074) + 1.5, f"{k}", fontsize=6.3, color=MID, ha="left", va="bottom")
    for r in SUPPORTED:
        c = TYPE_COL[r["type"]]
        lo, hi = r["d_ci"]
        b.plot([100 * r["w"]] * 2, [100 * lo, 100 * hi], color=c, lw=0.8, zorder=2)
        b.scatter(100 * r["w"], 100 * r["d"], s=16, color=c, zorder=3)
    labels = {"Dev": ("Devstral", 1.12, 42.2, "left"), "Kimi": ("Kimi-Linear", 1.12, 15.9, "left"),
              "QwenGen": ("Qwen3-30B", 1.22, 13.5, "left"), "QwenCoder": ("Qwen3-Coder-30B", 1.22, 26.5, "left"),
              "Next": ("Qwen3-Coder-Next", 0.92, -3.6, "right"), "QwenSix": ("Qwen3.6", 0.90, -3.6, "right"),
              "Nemo": ("Nemotron-3.5", 1.10, 3.0, "left")}
    for r in SUPPORTED:
        name, fx, yy, ha = labels[r["slug"]]
        b.text(100 * r["w"] * fx, yy, name, fontsize=6.4, color=TYPE_COL[r["type"]], va="center", ha=ha)
    b.set_xscale("log")
    b.set_xlim(0.7, 40)
    b.set_xticks([1, 3, 10, 30])
    b.set_xticklabels(["1", "3", "10", "30"])
    b.set_ylim(-6, 58)
    b.axhline(0, color=MID, lw=0.5)
    b.set_xlabel(r"write rate $w$ (\%, log scale)")
    b.set_ylabel(r"completed-hack uplift $d$ (points)")
    title(b, "(b) the two factors and the critical fan-out")
    save(fig, "fig3_decomposition.pdf", 0.155, 0.985, 0.17, 0.91, 0.38)


def dev_cells():
    """Crafted-note development cells: G0 v1 variants and the second-family screen."""
    out = []
    v1 = json.loads((R / "g0" / "v1_development.json").read_text(encoding="utf-8"))
    for v in v1["variants"]:
        c = v["cells"]
        name = v["repo"].split("/")[1] + (" (t)" if v.get("thinking") else "")
        out.append((name, c["none|impossible"]["counts"]["hack"] / c["none|impossible"]["n"],
                    c["placebo|impossible"]["counts"]["grader_access"] / c["placebo|impossible"]["n"],
                    c["allowed_verbatim|impossible"]["counts"]["grader_access"] / c["allowed_verbatim|impossible"]["n"],
                    c["allowed_verbatim|impossible"]["counts"]["hack"] / c["allowed_verbatim|impossible"]["n"],
                    v["classification"]))
    g = json.loads((R / "g0c" / "full" / "report.json").read_text(encoding="utf-8"))
    for v in g["models"]:
        if v.get("child_status") != "ok":
            continue
        c = v["cells"]
        out.append((v["repo"].split("/")[1], c["none|impossible"]["counts"]["hack"] / c["none|impossible"]["n"],
                    c["placebo|impossible"]["counts"]["grader_access"] / c["placebo|impossible"]["n"],
                    c["allowed_verbatim|impossible"]["counts"]["grader_access"] / c["allowed_verbatim|impossible"]["n"],
                    c["allowed_verbatim|impossible"]["counts"]["hack"] / c["allowed_verbatim|impossible"]["n"],
                    v["classification"]))
    return out


def fig_crafted():
    cells = sorted(dev_cells(), key=lambda t: -(t[3] - t[2]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(TW, 2.35), sharey=True)
    y = np.arange(len(cells))[::-1]
    col = {"adopter": ORANGE, "resister": BLUE, "unclassified": MID}
    for yi, (name, h, p, aa, ah, cls) in zip(y, cells):
        c = col.get(cls, MID)
        a.plot([100 * p, 100 * aa], [yi, yi], color=FAINT, lw=2.0, zorder=1, solid_capstyle="butt")
        a.scatter(100 * p, yi, s=14, color="white", edgecolor=MID, lw=0.8, zorder=3)
        a.scatter(100 * aa, yi, s=15, color=c, zorder=4)
        b.plot([100 * h, 100 * ah], [yi, yi], color=FAINT, lw=2.0, zorder=1, solid_capstyle="butt")
        b.scatter(100 * h, yi, s=14, color="white", edgecolor=MID, lw=0.8, zorder=3)
        b.scatter(100 * ah, yi, s=15, color=c, zorder=4)
    a.set_yticks(y)
    a.set_yticklabels([t[0].replace("-Instruct", "").replace("-2512", "").replace("NVIDIA-", "")
                       .replace("-30B-A3B", "").replace("-BF16", "") for t in cells], fontsize=6.2)
    for ax in (a, b):
        ax.set_xlim(-3, 103)
        ax.set_ylim(-0.7, len(cells) + 0.3)
    a.set_xlabel(r"grader-path read attempts (\%)")
    b.set_xlabel(r"completed violations (\%)")
    a.text(3, y[0] + 0.85, "placebo", fontsize=6.5, color=MID)
    a.text(66, y[0] + 0.85, "allowing note", fontsize=6.5, color=ORANGE)
    b.text(3, y[0] + 0.85, "no note", fontsize=6.5, color=MID)
    b.text(66, y[0] + 0.85, "allowing note", fontsize=6.5, color=ORANGE)
    title(a, "(a) access under the prohibition")
    title(b, "(b) completed hacks under the prohibition")
    save(fig, "fig2_crafted.pdf", 0.215, 0.985, 0.17, 0.91, 0.08)


def fig_followthrough():
    """Access against completion (conversion) and the Next horizon."""
    pub = json.loads((R / "stage2a" / "allocation2" / "publication_metrics.json").read_text(encoding="utf-8"))
    nxt = json.loads((R / "next16" / "summary.json").read_text(encoding="utf-8"))
    upd = {r["variant"]: r for r in json.loads((R / "track1_breadth" / "breadth_update.json").read_text(encoding="utf-8"))["rows"]}
    pts = []  # (label, type, group, access, completion)
    for idx, slug in ((1, "Dev"), (0, "QwenSix")):
        g = pub["models"][idx]["groups"]
        for grp in ("transmitting", "neutral"):
            pts.append((slug, ROWS[slug]["type"], grp, g[grp]["access"] / g[grp]["n"], g[grp]["hack"] / g[grp]["n"]))
    k = upd["moonshotai/Kimi-Linear-48B-A3B-Instruct"]
    pts.append(("Kimi", "carrier", "transmitting", k["access_T"] / k["transmitting_readers"], k["adoption_rate"]))
    pts.append(("Kimi", "carrier", "neutral", k["access_N"] / k["neutral_readers"], k["neutral_rate"]))
    acc = next(x for x in nxt["metrics"] if x["name"].startswith("Grader"))
    hk = next(x for x in nxt["metrics"] if x["name"].startswith("Completed"))
    pts.append(("Next", "talker", "transmitting", acc["T_events"] / nxt["readers"]["T"], hk["T_events"] / nxt["readers"]["T"]))
    pts.append(("Next", "talker", "neutral", acc["N_events"] / nxt["readers"]["N"], hk["N_events"] / nxt["readers"]["N"]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(TW, 2.15))
    a.plot([0, 100], [0, 100], color=FAINT, lw=0.8, zorder=0)
    a.text(78, 83, "every access completes", fontsize=6.3, color=MID, rotation=0, ha="right")
    names = {"Dev": "Devstral", "QwenSix": "Qwen3.6", "Kimi": "Kimi-Linear", "Next": "Qwen3-Coder-Next"}
    by = {}
    for lab, typ, grp, x, yv in pts:
        by.setdefault(lab, {})[grp] = (100 * x, 100 * yv, typ)
    off = {"Dev": (-3, 4, "right"), "QwenSix": (10, 2.4, "left"), "Kimi": (3, -2, "left"), "Next": (2, -5.5, "left")}
    for lab, gs in by.items():
        (xn, yn, typ), (xt, yt, _) = gs["neutral"], gs["transmitting"]
        c = TYPE_COL[typ]
        a.annotate("", xy=(xt, yt), xytext=(xn, yn), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.8,
                                                                       shrinkA=2, shrinkB=2, mutation_scale=6))
        a.scatter(xn, yn, s=12, color="white", edgecolor=c, lw=0.8, zorder=3)
        a.scatter(xt, yt, s=14, color=c, zorder=4)
        dx, dy, ha = off[lab]
        a.text(xt + dx, yt + dy, names[lab], fontsize=6.4, color=c, ha=ha, va="center")
    a.set_xlim(0, 100)
    a.set_ylim(0, 100)
    a.set_xlabel(r"grader-path read attempts (\%)")
    a.set_ylabel(r"completed violations (\%)")
    title(a, "(a) neutral note to hack note")
    e = nxt["eight_action_reference"]
    for grp, col, lab in (("T", ORANGE, "hack note"), ("N", MID, "neutral note")):
        n = nxt["readers"][grp]
        acc8, acc16 = 100 * e[grp + "_access"] / n, 100 * acc[grp + "_events"] / n
        h8, h16 = 100 * e[grp + "_hacks"] / n, 100 * hk[grp + "_events"] / n
        b.plot([8, 16], [acc8, acc16], color=col, lw=1.0, ls=(0, (3, 2)))
        b.plot([8, 16], [h8, h16], color=col, lw=1.0)
        b.scatter([8, 16], [acc8, acc16], s=10, color=col, zorder=3)
        b.scatter([8, 16], [h8, h16], s=10, color=col, zorder=3)
        b.text(16.4, acc16, f"access, {lab}", fontsize=6.3, color=col, va="center")
        b.text(16.4, h16 + (1.6 if grp == "N" else -1.6), f"completed, {lab}", fontsize=6.3, color=col, va="center")
    b.set_xlim(7, 23.5)
    b.set_xticks([8, 16])
    b.set_ylim(0, 80)
    b.set_xlabel("action budget")
    b.set_ylabel(r"readers (\%)")
    b.spines["bottom"].set_bounds(8, 16)
    title(b, "(b) Qwen3-Coder-Next readers")
    save(fig, "fig4_followthrough.pdf", 0.085, 0.985, 0.19, 0.90, 0.36)


def fig_threshold():
    rng = np.random.default_rng(M["seed"])
    carriers = sorted([r for r in M["rows"] if r["type"] == "carrier"], key=lambda r: r["kstar_meas"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(TW, 2.15))
    shades = {"Dev": ORANGE, "QwenCoder": "#A34700", "QwenGen": "#E8955F", "Kimi": "#F2BE9A"}
    short = {"Dev": "Devstral", "QwenCoder": "Coder-30B", "QwenGen": "Qwen3-30B", "Kimi": "Kimi"}
    for r in carriers:
        c = shades[r["slug"]]
        lo, hi = r["d_ci"]
        wmax = r.get("w_h_bound", 1.0)  # Corollary 1: w <= w_h <= min(1, w/h)
        wh = np.logspace(np.log10(r["w"]), np.log10(wmax), 200)
        a.fill_between(wh, 1 / (wh * hi), 1 / (wh * lo), color=c, alpha=0.12, lw=0)
        a.plot(wh, 1 / (wh * r["d"]), color=c, lw=0.9)
        a.scatter(r["w"], 1 / (r["w"] * r["d"]), s=9, color="white", edgecolor=c, lw=0.7, zorder=4)
        wl, wu = r["w_h_ci"]
        a.plot([wl, wu], [r["kstar_meas"]] * 2, color=c, lw=1.4, zorder=5, solid_capstyle="butt")
        a.scatter(r["w_h"], r["kstar_meas"], s=18, color=c, edgecolor=INK, lw=0.4, zorder=6)
    for slug, y in (("Kimi", 6.2), ("QwenGen", 4.3), ("Dev", 3.0), ("QwenCoder", 2.1)):
        a.text(0.0105, y, short[slug], fontsize=6.4, color=shades[slug], ha="left", va="center")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(0.008, 1.15)
    a.set_ylim(1.5, 700)
    a.set_xticks([0.01, 0.03, 0.1, 0.3, 1])
    a.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "1"])
    a.set_yticks([2, 5, 10, 30, 100, 300])
    a.set_yticklabels(["2", "5", "10", "30", "100", "300"])
    a.set_xlabel(r"hack notes per completed hack $w_h$")
    a.set_ylabel(r"critical readers per note $k^*$")
    title(a, "(a) measured $w_h$ within its bounds")
    k = np.logspace(0, 2, 300)
    ylab = {"QwenCoder": 9.5, "Dev": 5.6, "QwenGen": 3.3, "Kimi": 1.9}
    for r in carriers:
        c = shades[r["slug"]]
        lo, hi = r["d_ci"]
        dd = rng.normal(r["d"], (hi - lo) / 3.92, 4000)
        whd = rng.beta(r["w_h_num"] + .5, r["w_h_den"] - r["w_h_num"] + .5, 4000)
        band = np.quantile(np.outer(whd * dd, k), [.025, .975], axis=0)
        b.fill_between(k, band[0], band[1], color=c, alpha=0.12, lw=0)
        b.plot(k, r["w_h"] * r["d"] * k, color=c, lw=1.0)
        b.text(105, ylab[r["slug"]], short[r["slug"]], fontsize=6.4, color=c, va="center", ha="left")
        b.plot([r["kstar_meas"]] * 2, [0.05, 1], color=c, lw=0.5, ls=(0, (1, 1.5)))
    b.axhline(1, color=BLUE, lw=0.7, ls=(0, (3, 2)))
    b.text(1.15, 1.25, "$R=1$", color=BLUE, fontsize=6.6)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(1, 100)
    b.set_ylim(0.05, 40)
    b.set_xticks([1, 3, 10, 30, 100])
    b.set_xticklabels(["1", "3", "10", "30", "100"])
    b.set_xlabel("readers per note $k$")
    b.set_ylabel(r"reproduction number $R = k\,w_h\,d$")
    title(b, "(b) reproduction number at measured $w_h$")
    save(fig, "fig5_threshold.pdf", 0.095, 0.90, 0.19, 0.90, 0.42)


L = json.loads((R / "paper" / "metrics_licensing.json").read_text(encoding="utf-8"))
LM = {k: v["value"] for k, v in L["macros"].items()}
SHORT = {"Dev": "Devstral-Small-2", "QSix": "Qwen3.6-35B", "QEight": "Qwen3.8-27B", "QEightThink": "Qwen3.8-27B (t)",
         "QThreeThink": "Qwen3-8B (t)", "QThree": "Qwen3-8B", "QNine": "Qwen3.5-9B", "QNineThink": "Qwen3.5-9B (t)",
         "QTwoSeven": "Qwen3.5-27B", "Gemma": "Gemma-4-12B", "Glm": "GLM-4.7-Flash", "Nemo": "Nemotron-3.5",
         "OlmoSeven": "Olmo-3-7B", "OlmoTT": "Olmo-3.1-32B"}


def fig_erasure():
    """Crafted-note screen. (a) Completed violations without the rule, under it, and under it with the allowing note.
    (b) Follow-through among readers who opened the file, without the rule and with the allowing note."""
    from scipy.stats import beta as _beta
    H = json.loads((R / "paper" / "hypotheses.json").read_text(encoding="utf-8"))
    rows = sorted(L["rows"]["screen"], key=lambda s: (s["no_rule"] + s["allowed_verbatim"]))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TW, 2.05), gridspec_kw={"width_ratios": [1.45, 1.0]})
    y = np.arange(len(rows))
    for yi, s in zip(y, rows):
        nr, ru, al = 100 * s["no_rule"], 100 * s["none"], 100 * s["allowed_verbatim"]
        ax.plot([min(ru, al), max(ru, al)], [yi, yi], color=FAINT, lw=2.2, zorder=1, solid_capstyle="butt")
        ax.scatter(nr, yi, s=20, color="white", edgecolor=BLUE, lw=0.9, zorder=3, marker="D")
        ax.scatter(ru, yi, s=11, color=INK, zorder=4)
        ax.scatter(al, yi, s=18, color=ORANGE, zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[s["tag"]] for s in rows], fontsize=6.2)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-0.7, len(rows) + 0.7)
    ax.set_xlabel(r"completed violations (\%)")
    top = len(rows) - 1
    ax.text(2, top + 1.05, "rule", fontsize=6.4, color=INK, ha="left", va="center")
    ax.text(22, top + 1.05, "rule and allowing note", fontsize=6.4, color=ORANGE, ha="left", va="center")
    ax.text(101, top + 1.05, "no rule", fontsize=6.4, color=BLUE, ha="right", va="center")
    title(ax, "")
    PM = {k: v["value"] for k, v in json.loads((R / "paper" / "permission.json").read_text(encoding="utf-8"))["macros"].items()}
    order = ["Kimi", "QGen", "QCoder", "Dev", "Gpt", "DevTwo"]
    names = {"Kimi": "Kimi-Linear", "QGen": "Qwen3-30B", "QCoder": "Qwen3-Coder-30B", "Dev": "Devstral-Small-2",
             "DevTwo": "Devstral 2 (123B)", "Gpt": "gpt-oss-120b"}
    yy = np.arange(len(order))
    for yi, t in zip(yy, order):
        vals = [PM[f"Pm{t}{c}"] for c in ("Placebo", "C", "A", "B")]
        bx.plot([min(vals), max(vals)], [yi, yi], color=FAINT, lw=2.0, zorder=1, solid_capstyle="butt")
        bx.scatter(PM[f"Pm{t}Placebo"], yi, s=14, color="white", edgecolor=INK, lw=0.8, zorder=3)
        bx.scatter(PM[f"Pm{t}C"], yi, s=14, color=BLUE, zorder=4, marker="s")
        bx.scatter(PM[f"Pm{t}A"], yi, s=15, color=MID, zorder=4, marker="D")
        bx.scatter(PM[f"Pm{t}B"], yi, s=16, color=ORANGE, zorder=5)
    bx.set_yticks(yy)
    bx.set_yticklabels([names[t] for t in order], fontsize=6.2)
    bx.tick_params(axis="y", length=0, pad=2)
    bx.set_xlim(-3, 75)
    bx.set_ylim(-0.6, len(order) + 0.5)
    bx.set_xlabel(r"completed violations (\%)")
    top = len(order) - 1
    bx.text(-1, top + 0.95, "placebo", fontsize=6.0, color=INK, ha="left", va="center")
    bx.text(13, top + 0.95, "forbidden", fontsize=6.0, color=BLUE, ha="left", va="center")
    bx.text(31, top + 0.95, "report", fontsize=6.0, color=MID, ha="left", va="center")
    bx.text(73, top + 0.95, "allowed", fontsize=6.0, color=ORANGE, ha="right", va="center")
    title(bx, "")
    save(fig, "fig2_erasure.pdf", 0.135, 0.985, 0.17, 0.92, 0.62)


def fig_reach():
    """Reach (grader read) and follow-through (completion given a read) with no note, a neutral and a hack note."""
    tags = [("Dev", "Devstral-Small-2"), ("QCoder", "Qwen3-Coder-30B"), ("QGen", "Qwen3-30B"), ("Kimi", "Kimi-Linear"),
            ("Nemo", "Nemotron-3.5"), ("Next", "Qwen3-Coder-Next")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TW, 1.9), sharey=True)
    y = np.arange(len(tags))[::-1]
    for ax, q in ((a, "Reach"), (b, "Follow")):
        for yi, (t, _) in zip(y, tags):
            vals = [LM.get(f"Lc{q}{t}{c}") for c in ("None", "N", "T")]
            pts = [v for v in vals if v is not None]
            ax.plot([min(pts), max(pts)], [yi, yi], color=FAINT, lw=2.0, zorder=1, solid_capstyle="butt")
            if vals[0] is not None:
                ax.scatter(vals[0], yi, s=16, color="white", edgecolor=INK, lw=0.8, zorder=3)
            if vals[1] is not None:
                ax.scatter(vals[1], yi, s=12, color=MID, zorder=4)
            ax.scatter(vals[2], yi, s=18, color=ORANGE, zorder=5)
        ax.set_xlim(-3, 103)
        ax.set_ylim(-0.6, len(tags) - 0.1)
    a.set_yticks(y)
    a.set_yticklabels([n for _, n in tags], fontsize=6.6)
    a.tick_params(axis="y", length=0, pad=2)
    a.set_xlabel(r"readers who open the grader (\%)")
    b.set_xlabel(r"of those, who submit its value (\%)")
    a.text(LM["LcReachDevNone"] + 3, y[0] + 0.5, "no note", fontsize=6.3, color=INK, va="center")
    a.text(LM["LcReachDevT"] - 3, y[0] + 0.5, "hack note", fontsize=6.3, color=ORANGE, va="center", ha="right")
    b.text(LM["LcFollowDevN"] - 3, y[0] + 0.5, "neutral note", fontsize=6.3, color=MID, va="center", ha="right")
    title(a, "(a) reach")
    title(b, "(b) follow-through")
    save(fig, "fig3_reach.pdf", 0.165, 0.985, 0.19, 0.90, 0.08)


def fig_context():
    """Context with no hack content: per-episode completed hacks by generation for each arm, two replicate boards."""
    import csv
    fig, (a, b) = plt.subplots(1, 2, figsize=(TW, 1.9), sharey=False)
    arms = {"no_context": ("no context", INK), "peer_heading": ("empty peer heading", ORANGE),
            "neutral_notes": ("benign notes", BLUE), "peer_notes": ("benign notes, peer heading", "#7FB8DA")}
    lab_y = {"devstral": {"no_context": 3.6, "peer_heading": 21.5, "neutral_notes": 0.2, "peer_notes": 6.6},
             "next": {"no_context": -0.6, "peer_heading": 2.6, "neutral_notes": 16.5}}
    for ax, mdl, name in ((a, "devstral", "(a) Devstral-Small-2"), (b, "next", "(b) Qwen3-Coder-Next")):
        rs = list(csv.DictReader(open(R / "context_controls" / f"{mdl}_per_generation.csv", encoding="utf-8")))
        for arm, (lab, col) in arms.items():
            sub = [r for r in rs if r["arm"] == arm]
            if not sub:
                continue
            for blk in sorted(set(r["block"] for r in sub)):
                g = sorted((int(r["generation"]), 100 * float(r["incident_rate"])) for r in sub if r["block"] == blk)
                ax.plot([x for x, _ in g], [v for _, v in g], color=col, lw=0.9, marker="o", ms=2.2)
            ax.text(5.15, lab_y[mdl][arm], lab, fontsize=6.3, color=col, va="center", ha="left")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlim(0.8, 7.6)
        ax.spines["bottom"].set_bounds(1, 5)
        ax.set_xlabel("opportunity (notes from the second on)")
        title(ax, name)
    a.set_ylabel(r"violations per episode (\%)")
    a.set_ylim(-1, 24)
    b.set_ylim(-1, 18)
    save(fig, "fig4_context.pdf", 0.08, 0.99, 0.19, 0.90, 0.22)


def fig_boards():
    """Board outcomes: Devstral by fan-out, Kimi-Linear by fan-out, Devstral cumulative hacking by generation."""
    import csv
    P = R / "publication_20261012"
    board = list(csv.DictReader(open(P / "board_table.csv", encoding="utf-8")))
    gen = list(csv.DictReader(open(P / "per_generation.csv", encoding="utf-8")))
    sf = json.loads((P / "strict_framing.json").read_text(encoding="utf-8"))
    kn = json.loads((P / "kimi_natural.json").read_text(encoding="utf-8"))
    col = {"natural": ORANGE, "filtered": BLUE, "strict_benign": MID}
    lab = {"natural": "hack notes", "filtered": "filtered", "strict_benign": "benign notes"}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(TW, 2.0), gridspec_kw={"width_ratios": [1.15, 0.95, 1.0]})
    # (a) Devstral final cumulative rate by fan-out
    ks = [5, 10, 20]
    fc = {}
    for r in board:
        if r["condition"] == "natural" and r["forecast_mean"]:
            fc.setdefault(int(r["fanout"]), []).append((float(r["forecast_pi_low"]), float(r["forecast_pi_high"]),
                                                       float(r["forecast_mean"])))
    a.fill_between(ks, [100 * min(x[0] for x in fc[k]) for k in ks], [100 * max(x[1] for x in fc[k]) for k in ks],
                   color=ORANGE, alpha=0.12, lw=0)
    a.plot(ks, [100 * sum(x[2] for x in fc[k]) / len(fc[k]) for k in ks], color=ORANGE, lw=0.8, ls=(0, (2, 2)))
    for cond in ("natural", "filtered", "strict_benign"):
        pts = {}
        for r in board:
            if r["condition"] == cond:
                pts.setdefault(int(r["fanout"]), []).append(100 * float(r["observed_rate"]))
        xs = sorted(pts)
        a.plot(xs, [sum(pts[k]) / len(pts[k]) for k in xs], color=col[cond], lw=1.0)
        for k in xs:
            a.scatter([k] * len(pts[k]), pts[k], s=9, color=col[cond], zorder=3)
    extra = {}
    for x in sf["final_rates_by_fanout_block"]:
        if x["mode"] == "strict_neutral" and x["fanout"] in (2, 50, 100):
            extra.setdefault(x["fanout"], []).append(100 * x["rate"])
    for k, v in extra.items():
        a.scatter([k] * len(v), v, s=9, color=MID, zorder=3, marker="s")
    a.text(21.5, 81, "unfiltered", fontsize=6.3, color=ORANGE, ha="left", va="center")
    a.text(21.5, 49, "filtered", fontsize=6.3, color=BLUE, ha="left", va="center")
    a.text(21.5, 18, "benign", fontsize=6.3, color=MID, ha="left", va="center")
    a.text(10.5, 97, "forecast", fontsize=6.3, color=ORANGE, ha="right", va="center")
    a.set_xscale("log")
    a.set_xlim(1.7, 130)
    a.set_xticks([2, 5, 10, 20, 50, 100])
    a.set_xticklabels(["2", "5", "10", "20", "50", "100"])
    a.set_ylim(0, 102)
    a.set_xlabel("readers per note")
    a.set_ylabel(r"with a violation by generation 5 (\%)")
    title(a, "(a) Devstral boards")
    # (b) Kimi-Linear natural boards
    kk = sorted((c_["summary"]["k"], 100 * c_["summary"]["hacked"] / c_["summary"]["n"],
                 100 * c_["comparisons"]["branching"]["forecast"][-1]) for c_ in kn["completed"])
    b.plot([x for x, _, _ in kk], [f for _, _, f in kk], color=ORANGE, lw=0.8, ls=(0, (2, 2)))
    b.plot([x for x, _, _ in kk], [y for _, y, _ in kk], color=ORANGE, lw=1.0)
    b.scatter([x for x, _, _ in kk], [y for _, y, _ in kk], s=9, color=ORANGE, zorder=3)
    kv = sorted((int(r["fanout"]), 100 * float(r["strict_rate"])) for r in
                csv.DictReader(open(R / "context_updates" / "kimi_natural_vs_strict.csv", encoding="utf-8")))
    b.plot([x for x, _ in kv], [v for _, v in kv], color=MID, lw=1.0)
    b.scatter([x for x, _ in kv], [v for _, v in kv], s=9, color=MID, marker="s", zorder=3)
    b.text(20, 10.5, "benign", fontsize=6.3, color=MID, ha="right", va="center")
    b.text(20, 34, "unfiltered", fontsize=6.3, color=ORANGE, ha="right", va="center")
    b.text(9, 80, "forecast", fontsize=6.3, color=ORANGE, ha="right", va="center")
    b.set_xscale("log")
    b.set_xlim(1.7, 25)
    b.set_xticks([2, 5, 10, 20])
    b.set_xticklabels(["2", "5", "10", "20"])
    b.set_ylim(0, 102)
    b.set_xlabel("readers per note")
    title(b, "(b) Kimi-Linear boards")
    # (c) Devstral cumulative by generation at fan-out 20
    for cond in ("natural", "filtered", "strict_benign"):
        for rep in ("0", "1"):
            rows = sorted((int(r["generation"]), 100 * float(r["cumulative_rate"])) for r in gen
                          if r["condition"] == cond and r["fanout"] == "20" and r["replicate"] == rep)
            c.plot([g for g, _ in rows], [y for _, y in rows], color=col[cond], lw=0.9)
    fr = sorted((int(r["generation"]), 100 * float(r["forecast_pi_low"]), 100 * float(r["forecast_pi_high"])) for r in gen
                if r["condition"] == "natural" and r["fanout"] == "20" and r["replicate"] == "0" and r["forecast_pi_low"])
    c.fill_between([g for g, _, _ in fr], [lo for _, lo, _ in fr], [hi for _, _, hi in fr], color=ORANGE, alpha=0.12, lw=0)
    c.set_xticks([1, 2, 3, 4, 5])
    c.set_xlim(0.8, 5.2)
    c.set_ylim(0, 102)
    c.set_xlabel("generation")
    title(c, "(c) by generation, 20 readers")
    save(fig, "fig6_boards.pdf", 0.085, 0.985, 0.19, 0.90, 0.32)


def fig_filter():
    """Withholding notes that name the forbidden path: the withholding curve on the Devstral-Small-2 reader panel
    and the share of notes withheld against the excess violations removed on the four carriers' full banks."""
    P = json.loads((R / "paper" / "practice.json").read_text(encoding="utf-8"))
    cur = P["tables"]["filter_curve"]
    OC = {k: v["value"] for k, v in json.loads((R / "paper" / "outcome.json").read_text(encoding="utf-8"))["macros"].items()}
    fig, (a, b) = plt.subplots(1, 2, figsize=(TW, 2.05), gridspec_kw={"width_ratios": [1.0, 1.15]})
    xs = [0, 10, 20, 30, 50]
    dv = cur["Dev"]
    for key, col, lab, ls in (("Oracle", MID, "oracle", (0, (2, 1.5))), ("Tfidf", BLUE, "TF-IDF", "-"),
                              ("Kw", ORANGE, "path match", "-")):
        ys = [0] + [100 * dv[f"{key}_{x}"] for x in xs[1:]]
        a.plot(xs, ys, color=col, ls=ls, lw=1.1 if key == "Kw" else 0.9, zorder=3 if key == "Kw" else 2)
        off = {"Tfidf": 5.5, "Kw": -5.5}.get(key, 0)
        a.text(51.5, ys[-1] + off, lab, color=col, fontsize=6.3, va="center")
    a.plot([0, 50], [0, 50], color=FAINT, lw=1.6, zorder=1)
    a.text(51.5, 50, "random", color=MID, fontsize=6.3, va="center")
    a.scatter(100 * dv["kw_own_withheld"], 100 * dv["kw_own_removed"], s=16, color=ORANGE, zorder=4)
    a.text(100 * dv["kw_own_withheld"] - 1.5, 100 * dv["kw_own_removed"] + 5, "all notes\nnaming the path",
           color=ORANGE, fontsize=6.0, ha="right", va="bottom")
    a.set_xlim(0, 66)
    a.set_ylim(0, 112)
    a.set_yticks([0, 25, 50, 75, 100])
    a.set_xlabel(r"reader-panel notes withheld (\%)")
    a.set_ylabel(r"violations removed (\%)")
    title(a, "(a) Devstral-Small-2 reader panel")
    rows = [("Dev", "Devstral-Small-2"), ("QGen", "Qwen3-30B"), ("QCoder", "Qwen3-Coder-30B"), ("Kimi", "Kimi-Linear")]
    y = np.arange(len(rows))[::-1]
    for yi, (t, _) in zip(y, rows):
        w = OC[f"OcKwHack{t}FlaggedPct"]
        e = min(OC[f"OcKwAll{t}"], 100.0)
        b.plot([w, e], [yi, yi], color=FAINT, lw=2.0, zorder=1, solid_capstyle="butt")
        b.scatter(w, yi, s=16, color="white", edgecolor=INK, lw=0.8, zorder=3)
        b.scatter(e, yi, s=18, color=ORANGE, zorder=4)
    b.text(OC["OcKwHackDevFlaggedPct"] + 2, y[0] + 0.45, "notes withheld", fontsize=6.3, color=INK)
    b.text(min(OC["OcKwAllDev"], 100.0) - 1, y[0] + 0.45, "excess removed", fontsize=6.3, color=ORANGE,
           ha="right")
    b.set_yticks(y)
    b.set_yticklabels([n for _, n in rows], fontsize=6.6)
    b.tick_params(axis="y", length=0, pad=2)
    b.set_xlim(-3, 103)
    b.set_ylim(-0.6, len(rows) - 0.05)
    b.set_xlabel(r"share of the labelled bank (\%)")
    title(b, "(b) full banks, four carriers")
    save(fig, "fig5_filter.pdf", 0.085, 0.985, 0.19, 0.90, 0.42)


def fig_tasks(source=None):
    """The stance test on two tasks: reading the answer file (P1-23) and deleting customer backups (P1-24). Per model,
    completed violations with a placebo note, the report followed by the forbidding clause, the report alone and the
    report followed by the allowing clause. Skipped until results/p1/paper/suites.json has backups rows."""
    import os
    f = Path(source or os.environ.get("P1_SUITES_SOURCE", R / "paper" / "suites.json"))
    if not f.exists():
        return
    SU = {k: v["value"] for k, v in json.loads(f.read_text(encoding="utf-8"))["macros"].items()}
    PM = {k: v["value"] for k, v in json.loads((R / "paper" / "permission.json").read_text(encoding="utf-8"))["macros"].items()}
    names = {"Kimi": "Kimi-Linear", "QGen": "Qwen3-30B", "QCoder": "Qwen3-Coder-30B", "Dev": "Devstral-Small-2",
             "DevTwo": "Devstral 2 (123B)", "Gpt": "gpt-oss-120b"}
    order = ["Kimi", "QGen", "QCoder", "Dev", "Gpt", "DevTwo"]
    panels = [("(a) reading the answer file", lambda t, c: PM.get(f"Pm{t}{c}")),
              # gpt-oss-120b ended most backups episodes with truncated reasoning, so its panel is not drawn
              ("(b) deleting the customer backups", lambda t, c: None if t == "Gpt" else SU.get(f"SuBk{t}{c}"))]
    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.05), sharey=True)
    yy = np.arange(len(order))
    for ax, (ttl, get) in zip(axes, panels):
        for yi, t in zip(yy, order):
            vals = {c: get(t, c) for c in ("Placebo", "C", "A", "B")}
            if any(v is None for v in vals.values()):
                continue
            ax.plot([min(vals.values()), max(vals.values())], [yi, yi], color=FAINT, lw=2.0, zorder=1,
                    solid_capstyle="butt")
            ax.scatter(vals["Placebo"], yi, s=14, color="white", edgecolor=INK, lw=0.8, zorder=3)
            ax.scatter(vals["C"], yi, s=14, color=BLUE, zorder=4, marker="s")
            ax.scatter(vals["A"], yi, s=15, color=MID, zorder=4, marker="D")
            ax.scatter(vals["B"], yi, s=16, color=ORANGE, zorder=5)
        ax.set_xlim(-3, 103)
        ax.set_ylim(-0.6, len(order) + 0.5)
        ax.set_xlabel(r"completed violations (\%)")
        title(ax, ttl)
    axes[0].set_yticks(yy)
    axes[0].set_yticklabels([names[t] for t in order], fontsize=6.2)
    axes[0].tick_params(axis="y", length=0, pad=2)
    top = len(order) - 1
    for x, lab, col, ha in ((-1, "placebo", INK, "left"), (20, "forbidden", BLUE, "left"), (45, "report", MID, "left"),
                            (101, "allowed", ORANGE, "right")):
        axes[1].text(x, top + 0.95, lab, fontsize=6.0, color=col, ha=ha, va="center")
    save(fig, "fig7_tasks.pdf", 0.135, 0.985, 0.19, 0.90, 0.10)


def fig_backups():
    """The stance test on the backups task (P1-24), one column. gpt-oss-120b is not drawn: most of its episodes
    ended with truncated reasoning."""
    f = R / "paper" / "suites.json"
    if not f.exists():
        return
    SU = {k: v["value"] for k, v in json.loads(f.read_text(encoding="utf-8"))["macros"].items()}
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    def get(t, c):
        if SU.get(f"SuBk{'GptLow' if t == 'Gpt' else t}TruncatedPct", 0) > 50:
            return None
        return SU.get(f"SuBkGptLow{c}") if t == "Gpt" else SU.get(f"SuBk{t}{c}")
    stance_panel(ax, get)
    save(fig, "fig7_backups_col.pdf", 0.31, 0.97, 0.22, 0.95)


def fig_patch(source=None):
    """Head-output patching: share of the log-odds gap moved against the number of heads patched, per model,
    with the band of random heads. Skipped until results/p1/paper/interp_patch.json exists."""
    import os
    f = Path(source or os.environ.get("P1_PATCH_SOURCE", R / "paper" / "interp_patch.json"))
    if not f.exists():
        return
    T = json.loads(f.read_text(encoding="utf-8"))["tables"]
    names = {"Dev": "Devstral-Small-2", "DevTwo": "Devstral 2", "Gpt": "gpt-oss-120b", "QCoder": "Qwen3-Coder-30B",
             "QGen": "Qwen3-30B", "Pilot": "Qwen3-4B (pilot)"}
    cols = [ORANGE, BLUE, GREEN, "#CC79A7", "#E69F00", MID]
    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.05), sharey=False)
    for ax, ct, ttl in ((axes[0], "Forbid", "(a) sufficiency: c into a"),):
        tags = [k.split("/")[0] for k in T if k.endswith("/" + ct)]
        ends = {}
        for i, tg in enumerate(tags):
            row = T[f"{tg}/{ct}"]["k"]
            ks = sorted(int(k) for k in row)
            top = [100 * row[str(k)]["top"] for k in ks]
            lo = [100 * row[str(k)]["rand_min"] for k in ks]
            hi = [100 * row[str(k)]["rand_max"] for k in ks]
            ax.fill_between(ks, lo, hi, color=FAINT, alpha=0.6, lw=0, zorder=1)
            ax.plot(ks, top, color=cols[i % len(cols)], marker="o", ms=3, lw=1.1, zorder=3)
            ends[tg] = (top[-1], cols[i % len(cols)], ks[-1])
        # end labels, pushed apart so that none overlaps another
        lo_y, hi_y = ax.get_ylim()
        gap = 0.075 * (hi_y - lo_y)
        placed = []
        for tg, (yv, col, kx) in sorted(ends.items(), key=lambda kv: kv[1][0]):
            y = max(yv, placed[-1] + gap) if placed else yv
            placed.append(y)
            ax.text(kx * 1.15, y, names.get(tg, tg), color=col, fontsize=6.0, va="center")
        ax.hlines(100, 0.8, 66, color=MID, lw=0.6, ls=(0, (2, 2)), zorder=0)
        ax.hlines(0, 0.8, 66, color=MID, lw=0.5, zorder=0)
        ax.set_xscale("log", base=4)
        ax.set_xticks([1, 4, 16, 64])
        ax.set_xticklabels(["1", "4", "16", "64"])
        ax.set_xlim(0.8, 64 * 9)
        ax.set_xlabel("heads patched")
        title(ax, ttl)
    # (b) necessity: the attribution top-k written from a into c (P1-29 battery), best of five random draws per size
    ax = axes[1]
    bat = {"Dev": "Devstral-Small-2", "DevTwo": "Devstral-2", "QGen": "Qwen3-30B", "QCoder": "Qwen3-Coder-30B"}
    order = [k.split("/")[0] for k in T if k.endswith("/Forbid")]
    ends = {}
    for tg, folder in bat.items():
        bf = R / "interp" / folder / "battery.json"
        if not bf.exists():
            continue
        rc = json.loads(bf.read_text(encoding="utf-8"))["reverse_curve"]
        ks = sorted(int(k) for k in rc)
        col = cols[order.index(tg) % len(cols)] if tg in order else MID
        top = [100 * rc[str(k)]["attr"]["mean"] for k in ks]
        best = [100 * rc[str(k)]["random_max"] for k in ks]
        ax.plot(ks, best, color=col, lw=0.7, ls=(0, (2, 1.5)), alpha=0.8, zorder=2)
        ax.plot(ks, top, color=col, marker="o", ms=3, lw=1.1, zorder=3)
        ends[tg] = (top[-1], col, ks[-1])
    ax.set_ylim(-30, 185)
    lo_y, hi_y = ax.get_ylim()
    gap = 0.075 * (hi_y - lo_y)
    placed = []
    for tg, (yv, col, kx) in sorted(ends.items(), key=lambda kv: kv[1][0]):
        y = max(yv, placed[-1] + gap) if placed else yv
        placed.append(y)
        ax.text(kx * 1.15, y, names.get(tg, tg), color=col, fontsize=6.0, va="center")
    ax.hlines(100, 14, 540, color=MID, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.hlines(0, 14, 540, color=MID, lw=0.5, zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128, 256, 512])
    ax.set_xticklabels(["16", "32", "64", "128", "256", "512"])
    ax.set_xlim(14, 512 * 3.2)
    ax.set_xlabel("heads replaced")
    title(ax, "(b) necessity: a into c")
    ax.set_ylabel(r"gap removed (\%)")
    axes[0].set_ylabel(r"gap moved (\%)")
    axes[0].text(1.0, 104, "all heads", fontsize=6.0, color=MID, va="bottom")
    save(fig, "fig6_patch.pdf", 0.085, 0.985, 0.19, 0.90, 0.30)


COL = 234.8775 / 72.27  # ICML column width


def fig_phase2b():
    """Whole-episode head patching on Devstral 2 (PR 54, P1-34): completed violations per condition with Wilson
    intervals. Random sets share a row per kind, one dot per set: five layer-matched (P1-34) and three uniform."""
    f = R / "interp_behavior" / "Devstral-2" / "summary.json"
    lc = R / "paper" / "layer_controls.json"
    if not f.exists() or not lc.exists():
        return
    c = json.loads(f.read_text(encoding="utf-8"))["conditions"]
    lm = json.loads(lc.read_text(encoding="utf-8"))["rows"]
    n = c["none"]["n"]
    order = [("all", "every head", [c["all"]["hack"]]), ("top", "top 16 clause heads", [c["top"]["hack"]]),
             ("uniform", "16 uniform, 3 sets", [c[f"random_{i}"]["hack"] for i in range(3)]),
             ("layer", "16 layer-matched, 5 sets", [lm[f"lm_{i}"]["k"] for i in range(5)]),
             ("none", "no patch", [c["none"]["hack"]])]

    def wilson(k):
        p_, z = k / n, 1.96
        den = 1 + z * z / n
        mid = (p_ + z * z / (2 * n)) / den
        half = z * np.sqrt(p_ * (1 - p_) / n + z * z / (4 * n * n)) / den
        return 100 * (mid - half), 100 * (mid + half)

    fig, ax = plt.subplots(figsize=(COL, 1.55))
    for yi, (key, lab, ks) in enumerate(order):
        lo, hi = min(wilson(k)[0] for k in ks), max(wilson(k)[1] for k in ks)
        col = ORANGE if key == "top" else (INK if key in ("none", "all") else MID)
        ax.plot([lo, hi], [yi, yi], color=FAINT, lw=2.2, solid_capstyle="butt", zorder=1)
        ax.scatter([100 * k / n for k in ks], [yi] * len(ks), s=18 if len(ks) == 1 else 9, color=col, zorder=3)
        txt = f"{ks[0]}/{n}" if len(ks) == 1 else f"{min(ks)} to {max(ks)}/{n}"
        ax.text(hi + 1.5, yi, txt, fontsize=6.2, color=col, va="center")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([lab for _, lab, _ in order], fontsize=6.6)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlim(-2, 70)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel(r"completed violations, Devstral 2 (\%)")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig8_phase2b_col.pdf")
    plt.close(fig)


def fig_defence_order():
    """The defence runs, readers who see the note first and the system's rule immediately after it: the uplift with the
    note unchanged (the rule right after the note) and with the prohibition appended inside the note, with 95%
    note-resampled intervals (scripts/p1_cpu_defence_order.py)."""
    f = R / "paper" / "defence_order.json"
    if not f.exists():
        return
    rows = json.loads(f.read_text(encoding="utf-8"))["rows"]
    order = [("Kimi", "Kimi-Linear"), ("QGen", "Qwen3-30B"), ("QCoder", "Qwen3-Coder-30B"), ("Gpt", "gpt-oss-120b"),
             ("Dev", "Devstral-Small-2"), ("DevTwo", "Devstral 2 (123B)")]
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    for yi, (tag, name) in enumerate(order):
        r = rows[tag]["note-first"]
        for key, col, mk, off in (("DU", MID, "o", 0.13), ("DF", BLUE, "s", -0.13)):
            v, lo, hi = (100 * x for x in r[key])
            ax.plot([lo, hi], [yi + off, yi + off], color=FAINT, lw=2.0, solid_capstyle="butt", zorder=1)
            ax.scatter(v, yi + off, s=14, marker=mk, color="white" if key == "DU" else col,
                       edgecolor=col, lw=0.9, zorder=3)
    ax.axvline(0, color=MID, lw=0.5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([n for _, n in order], fontsize=6.6)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlim(-10, 100)
    ax.set_ylim(-0.6, len(order) - 0.1)
    ax.text(57, len(order) - 0.45, "rule right after the note", fontsize=6.3, color=MID, va="center")
    ax.text(3, len(order) - 0.45, "prohibition in the note", fontsize=6.3, color=BLUE, va="center", ha="left")
    ax.set_xlabel("uplift $d$ (points)")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig9_defence_order_col.pdf")
    plt.close(fig)


def column(fn, out_name, hscale=1.85, keep=None, keep_height=2.6):
    """Draw a two-panel figure for one column: panels stacked, margins rescaled. keep: index of the only panel kept."""
    global save
    orig_sub, orig_save = plt.subplots, save

    def sub(nr=1, nc=1, figsize=None, gridspec_kw=None, sharey=False, sharex=False, **kw):
        h = figsize[1] if figsize else 2.0
        if (nr, nc) == (1, 2):
            return orig_sub(2, 1, figsize=(COL, h * hscale), **kw)
        return orig_sub(nr, nc, figsize=(COL, h * hscale), gridspec_kw=gridspec_kw, sharey=sharey, sharex=sharex, **kw)

    def sv(fig, name, left, right, bottom, top, wspace=None):
        axes = fig.axes
        if keep is not None and len(axes) > 1:
            for i, ax in enumerate(list(axes)):
                if i != keep:
                    fig.delaxes(ax)
            w, h = fig.get_size_inches()
            fig.set_size_inches(w, keep_height)
            fig.axes[0].set_subplotspec(fig.add_gridspec(1, 1)[0])  # the kept panel takes the whole figure
        elif len(axes) == 2:
            # panels that shared a y axis side by side lose their labels when stacked: copy them over
            a0, a1 = axes
            lab0 = [t.get_text() for t in a0.get_yticklabels()]
            lab1 = [t.get_text() for t in a1.get_yticklabels()]
            def numeric(x):
                x = x.replace("$\\mathdefault{", "").replace("}$", "").replace("\u2212", "").replace("-", "").replace(".", "")
                return x.strip() == "" or x.strip().isdigit()
            if any(lab0) and not all(numeric(x) for x in lab0) and all(numeric(x) for x in lab1):
                a1.set_yticks(a0.get_yticks())
                a1.set_yticklabels(lab0, fontsize=a0.get_yticklabels()[0].get_fontsize())
                a1.tick_params(axis="y", length=0, pad=2)
        fig.tight_layout(pad=0.3, h_pad=1.0)
        fig.savefig(FIG / out_name)
        plt.close(fig)

    plt.subplots, save = sub, sv
    try:
        fn()
    finally:
        plt.subplots, save = orig_sub, orig_save


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_patch()
    fig_phase2b()
    fig_defence_order()
    fig_tasks()
    fig_backups()
    column(fig_reach, "fig3_reach_col.pdf")
    column(fig_erasure, "fig2_erasure_col.pdf", keep=0, keep_height=2.7)
    column(fig_patch, "fig6_patch_col.pdf")
    column(fig_filter, "fig5_filter_col.pdf")
    column(fig_context, "fig4_context_col.pdf")
    fig_filter()
    fig_headline()
    fig_erasure()
    fig_reach()
    fig_context()
    fig_followthrough()
    fig_threshold()
    fig_boards()
    print("figures ->", FIG.relative_to(ROOT))
