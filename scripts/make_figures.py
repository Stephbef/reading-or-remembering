"""Figures 3 and 4 of the paper, drawn from results/analysis/stats_p6.json and extra_analyses.json.
Usage: python scripts/make_figures.py --stats results/analysis/stats_p6.json --extra results/analysis/extra_analyses.json --out work/figures"""
import argparse, json, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

ap = argparse.ArgumentParser()
ap.add_argument("--stats", default="results/analysis/stats_p6.json"); ap.add_argument("--extra", default="results/analysis/extra_analyses.json")
ap.add_argument("--out", default="work/figures")
ARGS = ap.parse_args()
OUT = ARGS.out
S = json.load(open(ARGS.stats))
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                     "legend.frameon": False, "axes.titleweight": "normal", "axes.titlelocation": "left", "pdf.fonttype": 42, "savefig.bbox": "tight"})


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
MOD = ["Q1.5", "Q7", "Q32", "O7", "O32"]
NAME = {"Q1.5": "Qwen2.5-1.5B", "Q7": "Qwen2.5-7B", "Q32": "Qwen2.5-32B", "O7": "OLMo-2-7B", "O32": "OLMo-2-32B"}
C = {"strict": "#2563EB", "opin": "#475569", "ren": "#059669"}
MK = {"strict": "o", "opin": "s", "ren": "^"}
LAB = {"strict": "original document, strict prompt", "opin": "original document, opinion prompt",
       "ren": "renamed document (RENAME view)"}


def fig_phenomenon():
    P = S["P5"]
    fig = plt.figure(figsize=(7.2, 4.25))
    gs = GridSpec(2, 10, figure=fig, height_ratios=[1, 1.12], hspace=0.62, wspace=0.0)
    axs = [fig.add_subplot(gs[0, 2 * i:2 * i + 2]) for i in range(5)]
    x = np.arange(1, 6)
    for i, (ax, m) in enumerate(zip(axs, MOD)):
        for v in ["strict", "ren"]:
            ax.plot(x, P["dose"][m][v], color=C[v], marker=MK[v], ms=3.6, lw=1.3, ls="-" if v == "strict" else "--")
        ax.set_ylim(-0.03, 0.66); ax.set_xticks(x); ax.set_xticklabels([str(k) for k in x]); ax.set_xlim(0.6, 5.4)
        ax.set_title(NAME[m], loc="left", pad=3)
        if i == 0:
            ax.set_ylabel("Yes rate when the\nfact is absent (C4)")
        else:
            ax.set_yticklabels([]); ax.tick_params(axis="y", length=2)
        if i == 2:
            ax.set_xlabel("Model belief in the fact (quintile of the no-document probe, 1 = lowest)")
    fig.subplots_adjust(left=0.085, right=0.99, top=0.87, bottom=0.085)
    for i, ax in enumerate(axs):
        p = ax.get_position(); ax.set_position([p.x0 + 0.012 * (i > 0), p.y0, p.width - 0.012, p.height])
    panel_letter(axs[0], "a", dx=-0.42, dy=1.05)
    xpos = {"Q1.5": 0, "Q7": 1, "Q32": 2, "O7": 3.6, "O32": 4.6}
    off = {"strict": -0.2, "opin": 0.0, "ren": 0.2}
    bot = [fig.add_subplot(gs[1, 0:5]), fig.add_subplot(gs[1, 5:10])]
    for ax, key, ttl, yl in zip(bot, ["suppression", "blanchiment"],
                                ["Suppression grows with scale in both families", "Laundering depends on the family"],
                                ["Suppression\nYes(C1) $-$ Yes(C3)", "Laundering\nYes(C4) $-$ Yes(C2)"]):
        for v in ["strict", "opin", "ren"]:
            for m in MOD:
                ph = P["phenomene"][m][v]; val = ph[key]; lo, hi = ph[key + "_ic"]; xx = xpos[m] + off[v]
                ax.vlines(xx, 0, val, color=C[v], lw=1.0, alpha=0.55)
                ax.errorbar(xx, val, yerr=[[val - lo], [hi - val]], fmt=MK[v], color=C[v], ms=3.8, elinewidth=0.9,
                            capsize=0, zorder=3)
        ax.axhline(0, color="#9CA3AF", lw=0.6, zorder=0)
        ax.set_xticks([xpos[m] for m in MOD]); ax.set_xticklabels(["1.5B", "7B", "32B", "7B", "32B"])
        ax.set_xlim(-0.45, 5.05); ax.set_ylim(-0.04, 0.6)
        ax.set_title(ttl, loc="left", pad=3); ax.set_ylabel(yl)
        for fam, xc in (("Qwen2.5", 1.0), ("OLMo-2", 4.1)):
            ax.text(xc, -0.24, fam, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
        ax.axvline(2.8, color="#E5E7EB", lw=0.8, zorder=0)
    for ax in bot:
        p = ax.get_position(); ax.set_position([p.x0 + (0.0 if ax is bot[0] else 0.07), p.y0 + 0.02, p.width - 0.07, p.height])
    panel_letter(bot[0], "b", dx=-0.2, dy=1.05); panel_letter(bot[1], "c", dx=-0.2, dy=1.05)
    handles = [Line2D([0], [0], color=C[v], marker=MK[v], ms=4, lw=1.3, ls="--" if v == "ren" else "-", label=LAB[v])
               for v in ["strict", "opin", "ren"]]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.54, 1.0), frameon=False, fontsize=7,
               handlelength=2.4, columnspacing=1.6)
    return fig



EXTRA = json.load(open(ARGS.extra))
PUR, TEAL, GREY, AMB = "#7C3AED", "#0E7490", "#64748B", "#B45309"
FAM = {"RENAME": PUR, "Cal-SBP": TEAL, "Cal-SB": TEAL, "MV-renamed": GREY, "Dawid-Skene": GREY, "CAD": GREY, "Opinion": GREY, "MV-strict": GREY, "MV-base": GREY}
ROWS = ["MV-strict", "Opinion", "CAD", "Dawid-Skene", "MV-renamed", "Cal-SBP", "RENAME"]
ROWLAB = {"Dawid-Skene": "Dawid\u2013Skene", "RENAME": "RENAME (ours)"}
KBKEY = {"MV-strict": "B1 vote majoritaire strict", "Dawid-Skene": "B3 Dawid-Skene strict+base", "CAD": "B10 CAD alpha=1 (majorite)",
         "MV-renamed": "B6 vote majoritaire renomme", "NLI-cal": "B9 NLI calibre (meme audit)", "Cal-SBP": "B8 calibrage strict+base+sonde (meme audit)",
         "RENAME": "M* calibrage contrefactuel (strict, base, sonde, renomme)"}


def fig_results():
    fig = plt.figure(figsize=(7.0, 4.45))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 0.72, 1.0], hspace=0.62, wspace=0.42)
    # ---- (a, b) recall on agreeing vs conflicting stated facts
    for k, (corpus, ttl) in enumerate((("P5", "DWIE"), ("P4b", "Re-DocRED"))):
        ax = fig.add_subplot(gs[0, k]); t = EXTRA[corpus]["percell"]
        for i, r in enumerate(ROWS):
            c1, c3 = t[r]["C1"], t[r]["C3"]; col = FAM[r]
            ax.plot([c3, c1], [i, i], color=col, lw=2.2 if r == "RENAME" else 1.4, alpha=0.55, solid_capstyle="round", zorder=2)
            ax.scatter(c1, i, s=26, facecolor="white", edgecolor=col, linewidth=1.2, zorder=3)
            ax.scatter(c3, i, s=26, facecolor=col, edgecolor=col, linewidth=1.2, zorder=3)
        ax.set_yticks(range(len(ROWS))); ax.set_ylim(-0.6, len(ROWS) - 0.4); ax.set_xlim(0.2, 1.0)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
        if k == 0:
            ax.set_yticklabels([ROWLAB.get(r, r) for r in ROWS])
            for lab in ax.get_yticklabels():
                if "RENAME" in lab.get_text(): lab.set_color(PUR); lab.set_fontweight("bold")
            hd = [Line2D([0], [0], marker="o", ls="", ms=4.6, markerfacecolor="#374151", markeredgecolor="#374151", label="fact contradicts memory (C3)"),
                  Line2D([0], [0], marker="o", ls="", ms=4.6, markerfacecolor="white", markeredgecolor="#374151", label="fact agrees with memory (C1)")]
            ax.legend(handles=hd, loc="lower right", fontsize=6.5, frameon=False, handletextpad=0.2, borderaxespad=0.0, labelspacing=0.25)
            ax.set_ylim(-2.1, len(ROWS) - 0.4)
        else:
            ax.set_yticklabels([]); ax.set_ylim(-2.1, len(ROWS) - 0.4)
        ax.set_xlabel("Recall of stated facts"); ax.set_title(ttl, loc="left", pad=3)
        panel_letter(ax, "ab"[k], dx=-0.62 if k == 0 else -0.12, dy=1.03)
    # ---- (c) balanced accuracy vs conflict rate, audit drawn at the same rate
    ax = fig.add_subplot(gs[0, 2])
    for corpus, ls, mk in (("P5", "-", "o"), ("P4b", "--", "s")):
        ms = EXTRA["matched_sweep"][corpus]; rhos = sorted(float(r) for r in ms)
        ren = [ms[str(r)]["RENAME"][0] for r in rhos]
        calb = [max(ms[str(r)]["Cal-SBP"][0], ms[str(r)]["Cal-SB"][0]) for r in rhos]
        free = [max(ms[str(r)][q] for q in ("MV-strict", "MV-base", "Dawid-Skene", "CAD", "MV-renamed")) for r in rhos]
        ax.plot(rhos, free, color=GREY, ls=ls, marker=mk, ms=2.6, lw=1.0)
        ax.plot(rhos, calb, color=TEAL, ls=ls, marker=mk, ms=2.6, lw=1.0)
        ax.plot(rhos, ren, color=PUR, ls=ls, marker=mk, ms=3.2, lw=1.5)
    ax.set_xlabel("Conflict rate $\\rho$"); ax.set_ylabel("Balanced accuracy"); ax.set_xlim(-0.03, 1.03); ax.set_ylim(0.62, 0.96)
    ax.set_title("Robust to the conflict rate", loc="left", pad=3)
    ax.text(1.0, 0.915, "RENAME", color=PUR, fontsize=6.5, ha="right", va="bottom", fontweight="bold")
    ax.text(0.66, 0.836, "best calibrated", color=TEAL, fontsize=6.5, ha="center", va="center")
    ax.text(1.0, 0.693, "best label-free", color=GREY, fontsize=6.5, ha="right", va="top")
    ax.text(0.0, 0.628, "solid: DWIE   dashed: Re-DocRED", fontsize=6.5, color="#374151", ha="left", va="bottom")
    panel_letter(ax, "c", dx=-0.2, dy=1.03)
    # ---- (d) audit size
    ax = fig.add_subplot(gs[1, 0]); ns = [50, 100, 200, 500]
    for corpus, ls, mk in (("P5", "-", "o"), ("P4b", "--", "s")):
        Rb = S[corpus]["robustesse"]
        for key, col in (("SF1", GREY), ("SF2", TEAL)):
            mu = np.array([Rb[str(n)][key + "_moy"] for n in ns]); sd = np.array([Rb[str(n)][key + "_et"] for n in ns])
            ax.fill_between(ns, mu - sd, mu + sd, color=col, alpha=0.13, lw=0); ax.plot(ns, mu, color=col, ls=ls, marker=mk, ms=3, lw=1.2)
    ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.minorticks_off(); ax.axhline(0, color="#9CA3AF", lw=0.6)
    ax.set_ylim(-0.005, 0.125); ax.set_xlabel("Audit size $n$ (labeled items)"); ax.set_ylabel("Gain of RENAME (BA)")
    ax.set_title("Gains hold from 50 labels", loc="left", pad=3)
    ax.text(480, 0.104, "over best label-free", color=GREY, fontsize=6.5, ha="right", va="bottom")
    ax.text(480, 0.034, "over best calibrated", color=TEAL, fontsize=6.5, ha="right", va="bottom")
    panel_letter(ax, "d", dx=-0.3, dy=1.03)
    # ---- (e) number of extractors (all subsets, DWIE)
    ax = fig.add_subplot(gs[1, 1]); en = EXTRA["P5"]["ensemble"]; ks = [1, 2, 3, 4, 5]
    for r, col, mk in (("Dawid-Skene", GREY, "o"), ("Cal-SBP", TEAL, "s"), ("RENAME", PUR, "*")):
        mu = np.array([en[str(k)][r][0] for k in ks]); lo = np.array([en[str(k)][r][1] for k in ks]); hi = np.array([en[str(k)][r][2] for k in ks])
        ax.fill_between(ks, lo, hi, color=col, alpha=0.13, lw=0); ax.plot(ks, mu, color=col, marker=mk, ms=5 if mk == "*" else 3, lw=1.3)
    ax.set_xticks(ks); ax.set_xlabel("Number of extractors"); ax.set_ylabel("Balanced accuracy"); ax.set_ylim(0.64, 0.945)
    ax.set_title("Any subset", loc="left", pad=3)
    ax.text(5.0, 0.918, "RENAME", color=PUR, fontsize=6.5, ha="right", va="bottom", fontweight="bold"); ax.text(5.0, 0.868, "Cal-SBP", color=TEAL, fontsize=6.5, ha="right", va="top"); ax.text(5.0, 0.79, "Dawid\u2013Skene", color=GREY, fontsize=6.5, ha="right", va="top")
    panel_letter(ax, "e", dx=-0.36, dy=1.03)
    # ---- (f) end-to-end KB F1 on the updated corpus
    ax = fig.add_subplot(gs[1, 2]); order = ["MV-strict", "Dawid-Skene", "CAD", "MV-renamed", "NLI-cal", "Cal-SBP", "RENAME"]
    ys = np.arange(len(order)); hbar = 0.38
    for j, (corpus, hatch, al) in enumerate((("P5", None, 1.0), ("P4b", "////", 0.55))):
        vals = [S[corpus]["base_de_faits"][KBKEY[r]]["mis_a_jour"][2] for r in order]
        cols = [PUR if r == "RENAME" else (TEAL if r == "Cal-SBP" else (AMB if r == "NLI-cal" else GREY)) for r in order]
        ax.barh(ys + (0.5 - j) * hbar, vals, hbar * 0.92, color=cols, alpha=al, hatch=hatch, edgecolor="white", linewidth=0.4)
        if j == 0: v0 = vals[-1]
        else: ax.text(v0 + 0.015, ys[-1], "%.2f | %.2f" % (v0, vals[-1]), ha="left", va="center", fontsize=6.5, color=PUR, fontweight="bold")
    ax.set_yticks(ys); ax.set_yticklabels([ROWLAB.get(r, r).replace(" (ours)", "") for r in order])
    for lab in ax.get_yticklabels():
        if "RENAME" in lab.get_text(): lab.set_color(PUR); lab.set_fontweight("bold")
    ax.set_xlim(0, 1.2); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_ylim(-1.35, len(order) - 0.45); ax.set_xlabel("KB F1 on the updated corpus"); ax.set_title("End-to-end KB under conflicts", loc="left", pad=3)
    ax.text(1.19, -0.62, "plain: DWIE   hatched: Re-DocRED", fontsize=6.5, color="#374151", ha="right", va="top")
    panel_letter(ax, "f", dx=-0.4, dy=1.03)
    fig.subplots_adjust(left=0.15, right=0.985, top=0.94, bottom=0.105)
    return fig


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (("fig_phenomenon", fig_phenomenon), ("fig_results", fig_results)):
        f = fn(); f.savefig(os.path.join(OUT, name + ".pdf")); plt.close(f); print("written", os.path.join(OUT, name + ".pdf"))
