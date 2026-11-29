"""Slide and report figures, drawn from the committed dashboard data (data/app/).

python3 06_figures.py  ->  figures/<name>.png (300 dpi, for slides) and figures/<name>.pdf (vector, for the report)
"""
import difflib
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from config import RULES

matplotlib.use("Agg")
OUT = Path("figures")
OUT.mkdir(exist_ok=True)

# Source Sans 3 when its files are in fonts/ (SIL Open Font License); otherwise a close system sans.
for f in Path("fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
SANS = ["Source Sans 3", "Helvetica Neue", "Arial", "DejaVu Sans"]
SERIF = ["Charter", "Georgia", "DejaVu Serif"]
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
NAVY, NAVY_LIGHT, GRAY = "#1f3a5f", "#b9c6d8", "#9aa3af"
DEL_FG, DEL_BG, INS_FG, INS_BG = "#9b2c2c", "#f6dede", "#1f5f37", "#dcefe2"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": SANS, "font.size": 13, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.labelsize": 12, "axes.linewidth": 1,
    "xtick.color": MUTED, "ytick.color": INK, "xtick.labelsize": 12, "ytick.labelsize": 13,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white", "pdf.fonttype": 42,
})

res = json.loads(Path("data/app/results.json").read_text())
paras = pd.read_parquet("data/app/paragraphs.parquet")
comments = pd.read_parquet("data/app/comments.parquet")
ORDER = list(RULES)  # rule order used everywhere
SHORT = {k: RULES[k]["short"] for k in ORDER}


def save(fig, name: str, dpi: int = 300) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def ruled_table(rows: list[list[str]], header: list[str], name: str, align: list[str], bold=None,
                col_w: list[float] | None = None, width: float = 12.5, row_h: float = 0.42, fs: float = 13.5) -> None:
    """A booktabs-style table: rules above and below the header and at the bottom, no cell borders."""
    bold = bold or set()
    n = len(rows)
    fig = plt.figure(figsize=(width, row_h * (n + 1) + 0.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(n + 1.2, -0.2)
    ax.axis("off")
    col_w = col_w or [1 / len(header)] * len(header)
    xs = np.cumsum([0] + col_w[:-1])

    def put(r, c, text, weight="normal", color=INK):
        x = xs[c] + (col_w[c] - 0.01 if align[c] == "right" else 0.005)
        ax.text(x, r + 0.5, text, ha=align[c], va="center", fontsize=fs, fontweight=weight, color=color)

    for c, h in enumerate(header):
        put(0, c, h, "semibold", MUTED)
    for r, row in enumerate(rows, 1):
        for c, v in enumerate(row):
            put(r, c, v, "bold" if (r - 1, c) in bold else "normal")
    for y, lw in [(0.05, 1.4), (1.0, 0.8), (n + 1, 1.4)]:
        ax.plot([0, 1], [y, y], color=INK, lw=lw)
    save(fig, name)


# 1. The five rules (slide: Data) ------------------------------------------------------------------
people = comments.groupby("rule").dup_count.sum()
filings = comments.groupby("rule").size()
distinct = comments.groupby("rule").commenter.nunique()
sim = res["measures"]["similarity"]
rows = [[SHORT[k], RULES[k]["office"],
         f"{pd.Timestamp(RULES[k]['proposed_date']):%b %Y} – {pd.Timestamp(RULES[k]['final_date']):%b %Y}",
         f"{sim[k]['n']:,}", f"{filings[k]:,}", f"{distinct[k]:,}", f"{people[k]:,}"] for k in ORDER]
rows.append(["All five", "", "", f"{sum(sim[k]['n'] for k in ORDER):,}", f"{filings.sum():,}",
             f"{comments.commenter.nunique():,}", f"{people.sum():,}"])
ruled_table(rows, ["Rule", "EPA office", "Proposed – final", "Paragraphs", "Filings", "Distinct commenters", "People"],
            "rules_table", ["left", "left", "left", "right", "right", "right", "right"],
            bold={(len(rows) - 1, c) for c in range(7)}, col_w=[0.17, 0.25, 0.16, 0.09, 0.08, 0.16, 0.09])

# 2. Who the "people" are: mass campaigns vs everyone else (slide: Data analysis) ----------------------
camp = comments[comments.is_campaign].groupby("rule").dup_count.sum().reindex(ORDER, fill_value=0)
other = people.reindex(ORDER) - camp
fig, ax = plt.subplots(figsize=(8.5, 3.6))
y = np.arange(len(ORDER))[::-1]
ax.barh(y, camp / 1000, color=NAVY, height=0.6, label="Signed a mass-campaign letter")
ax.barh(y, other / 1000, left=camp / 1000, color=NAVY_LIGHT, height=0.6, label="Filed on their own")
for yi, k in zip(y, ORDER):
    ax.text(people[k] / 1000 + 2, yi, f"{distinct[k]:,} distinct commenters", va="center", fontsize=11.5, color=MUTED)
ax.set_yticks(y, [SHORT[k] for k in ORDER])
ax.set_xlabel("People who commented (thousands)")
ax.set_xlim(0, people.max() / 1000 * 1.38)
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower right", frameon=False, fontsize=11.5)
save(fig, "people_vs_commenters")

# 3. How much of each proposal was rewritten (slide: Data analysis) --------------------------------------
rates = pd.DataFrame([{"rule": SHORT[k], **sim[k]["revision_rate"]} for k in ORDER]).sort_values("rate")
fig, ax = plt.subplots(figsize=(7.5, 3.4))
yy = np.arange(len(rates))
ax.barh(yy, rates.rate, color=NAVY_LIGHT, height=0.58)
ax.errorbar(rates.rate, yy, xerr=[rates.rate - rates.lo, rates.hi - rates.rate], fmt="none", ecolor=NAVY,
            elinewidth=1.6, capsize=0)
for yi, (r, hi) in enumerate(zip(rates.rate, rates.hi)):
    ax.text(hi + 0.015, yi, f"{r:.0%}", va="center", fontsize=12.5, color=INK)
ax.set_yticks(yy, rates.rule)
ax.set_xlim(0, 0.8)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_xlabel("Share of proposed paragraphs rewritten (lines: 95% range)")
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
save(fig, "rewrite_share")

# 4. Matcher accuracy vs baselines (slide: Main results) --------------------------------------------------
ev = res["match_eval"]
METHODS = [("random", "Random pick"), ("tfidf", "Keyword (TF-IDF)"), ("embedding", "Meaning (embedding)"),
           ("hybrid", "Combined")]
rows, bold = [], set()
for i, k in enumerate(ORDER):
    accs = [ev[k][m]["acc@1"] for m, _ in METHODS]
    best = max(accs)
    rows.append([SHORT[k]] + [f"{a:.2f} ± {ev[k][m + '_sd']['acc@1']:.2f}" for a, (m, _) in zip(accs, METHODS)]
                + [f"{ev[k]['n_labeled_chunks']} / {ev[k]['n_labeled_comments']}"])
    bold |= {(i, j + 1) for j, a in enumerate(accs) if a == best}
ruled_table(rows, ["Rule"] + [lab for _, lab in METHODS] + ["Passages / comments"], "matcher_accuracy",
            ["left", "right", "right", "right", "right", "right"], bold=bold,
            col_w=[0.21, 0.14, 0.16, 0.18, 0.13, 0.18])
# slide version: no sample-size column, bigger type for a full-width, ~345 px tall slot on a 1920-wide slide
ruled_table([r[:-1] for r in rows], ["Rule"] + [lab for _, lab in METHODS], "matcher_accuracy_slide",
            ["left", "right", "right", "right", "right"], bold=bold, col_w=[0.27, 0.16, 0.19, 0.22, 0.16],
            width=10, row_h=0.3, fs=14)

# 5. Were commented paragraphs rewritten more often? (slide: Main results) ---------------------------------
PANELS = [("similarity", "Comment wording matched the paragraph"), ("citation", "Comment cited the section number")]
LO, HI = 0.25, 8


def ratio_chart(name: str, figsize: tuple, fs: float = 13, slide: bool = False) -> None:
    """Rule-adjusted ratio (with vs. without commenters) per rule, one panel per attention measure."""
    labels = ["All five rules" if slide else "All five rules\n(within-rule comparison)"] + [SHORT[k] for k in ORDER]
    keys = ["all"] + ORDER
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for ax, (m, title) in zip(axes, PANELS):
        yv = np.arange(len(keys))[::-1]
        for yi, k in zip(yv, keys):
            v = res["measures"][m][k].get("rr_any_vs_none")
            if not v:
                ax.text(1, yi, "not estimable: almost every paragraph had commenters" if not slide else
                        "not estimable (no uncommented group)", ha="center", va="center", fontsize=fs - 2.5,
                        color=GRAY, style="italic", bbox=dict(facecolor="white", edgecolor="none", pad=2))
                continue
            lo, hi = max(v["lo"], LO), min(v["hi"], HI)
            pooled = k == "all"
            color = NAVY if (v["lo"] > 1 or v["hi"] < 1) else GRAY
            ax.plot([lo, hi], [yi, yi], color=color, lw=2.8 if pooled else 2.2, solid_capstyle="butt")
            if v["hi"] > HI:
                ax.annotate("", xy=(HI * 1.04, yi), xytext=(HI * 0.86, yi),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
            ax.plot(v["rr"], yi, "D" if pooled else "o", color=color, ms=10 if pooled else 8, mec="white", mew=1.2)
            ax.text(min(v["hi"], HI) * (1.25 if v["hi"] > HI else 1.08), yi, f"{v['rr']:.2f}×", ha="left",
                    va="center", fontsize=fs - 1, color=color, fontweight="semibold" if pooled else "normal")
        ax.axvline(1, color=MUTED, lw=1, ls=(0, (4, 4)))
        ax.set_xscale("log")
        ax.set_xlim(LO, HI * 2.1)
        ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"], fontsize=fs - 1)
        ax.minorticks_off()
        ax.set_xlabel("Rewritten how many times as often (95% range)" if slide else
                      "Rewritten how many times as often\n(with vs. without commenters; 95% range)", fontsize=fs - 1)
        ax.set_title(title, loc="left", fontsize=fs + 0.5, fontweight="semibold", color=INK, pad=8)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(keys) - 0.4)
    axes[0].set_yticks(np.arange(len(keys))[::-1], labels, fontsize=fs)
    axes[0].get_yticklabels()[0].set_fontweight("semibold")
    fig.tight_layout(w_pad=3)
    save(fig, name)


ratio_chart("rewrite_ratios", (11, 4.4))
ratio_chart("rewrite_ratios_slide", (12.6, 3.6), fs=14, slide=True)  # full-width, ~450 px tall slot

# 6. Sensitivity to where "rewritten" is drawn (slide: Case study / sensitivity) ----------------------------
sens = pd.DataFrame([{"t": r["threshold"], **{f"{m}_{q}": r[m][q] for m in ("similarity", "citation")
                                            for q in ("rr", "lo", "hi")}} for r in res["sensitivity"]])


def sensitivity_chart(name: str, figsize: tuple, fs: float = 12, slide: bool = False) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    series = [("similarity", NAVY, NAVY_LIGHT, "Wording matched"), ("citation", GRAY, "#eceef1", "Section cited")]
    for m, color, band, lab in series:
        ax.fill_between(sens.t, sens[f"{m}_lo"], sens[f"{m}_hi"], color=band, alpha=0.55, lw=0)
        ax.plot(sens.t, sens[f"{m}_rr"], color=color, lw=2.4, marker="o", ms=6.5, label=lab)
        if slide:  # label each line at its right end instead of a legend
            ax.text(sens.t.iloc[-1] + 0.008, sens[f"{m}_rr"].iloc[-1], lab, color=color, fontsize=fs - 1,
                    va="center", fontweight="semibold")
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 4)))
    ax.axvline(0.75, color=MUTED, lw=1, ls=":")
    ax.set_yscale("log")
    ax.set_ylim(0.6, 5.5)
    ax.text(0.753, 0.63, "cutoff used", fontsize=fs - 2, color=MUTED, va="bottom")
    ax.set_yticks([0.75, 1, 1.5, 2, 3, 4], ["0.75", "1", "1.5", "2", "3", "4"], fontsize=fs - 1)
    ax.minorticks_off()
    ax.set_xticks(sens.t, [f"{t:.0%}" if slide else f"< {t:.0%}" for t in sens.t], fontsize=fs - 1)
    if slide:
        ax.set_xlim(sens.t.min() - 0.02, sens.t.max() + 0.12)
    ax.set_xlabel("“Rewritten” = less than this share of wording kept" if slide else
                  "“Rewritten” means less than this share of the wording survives", fontsize=fs - 1)
    ax.set_ylabel("Rewritten how many times as often", color=MUTED, fontsize=fs - 1)
    ax.tick_params(axis="y", colors=MUTED)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    if not slide:
        ax.legend(["Comment wording matched", "Section cited by number"], frameon=False, loc="upper right",
                  fontsize=fs - 0.5)
    save(fig, name)


sensitivity_chart("threshold_sensitivity", (7.5, 3.8), fs=12)
sensitivity_chart("threshold_sensitivity_slide", (7.6, 4.6), fs=17, slide=True)  # half-slide slot, ~800 px wide

# 7. What a rewrite looks like: redlines of PFAS paragraphs (slide: Case study) -----------------------------
def redline(a: str, b: str, name: str, w_in: float = 10.5, fs: float = 15) -> None:
    """Word-level redline: struck red = removed from the proposal, underlined green = added in the final rule."""
    aw, bw = a.split(), b.split()
    tokens = []  # (word, kind) with kind in {"same", "del", "ins"}
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw, autojunk=False).get_opcodes():
        if op == "equal":
            tokens += [(w, "same") for w in aw[i1:i2]]
        if op in ("replace", "delete"):
            tokens += [(w, "del") for w in aw[i1:i2]]
        if op in ("replace", "insert"):
            tokens += [(w, "ins") for w in bw[j1:j2]]
    k = fs / 15  # vertical metrics scale with the type size
    line_h = 0.36 * k
    fig = plt.figure(figsize=(w_in, 6))
    renderer = fig.canvas.get_renderer()
    probe = fig.text(0, 0, " ", fontsize=fs, family=SERIF)
    space = probe.get_window_extent(renderer).width / fig.dpi
    lines, cur, width = [], [], 0.0
    for w, kind in tokens:
        probe.set_text(w)
        ww = probe.get_window_extent(renderer).width / fig.dpi
        if cur and width + ww > w_in - 0.5:
            lines.append(cur)
            cur, width = [], 0.0
        cur.append((w, kind, ww))
        width += ww + space
    lines.append(cur)
    probe.remove()
    h = line_h * len(lines) + 0.3 * k
    fig.set_size_inches(w_in, h)
    for li, line in enumerate(lines):
        x, yv = 0.25, h - 0.25 * k - li * line_h
        for i, (w, kind, ww) in enumerate(line):
            color = {"same": INK, "del": DEL_FG, "ins": INS_FG}[kind]
            if kind != "same":
                joins = i + 1 < len(line) and line[i + 1][1] == kind
                fig.patches.append(matplotlib.patches.Rectangle(
                    ((x - 0.03) / w_in, (yv - 0.09 * k) / h), (ww + 0.06 + (space - 0.06 if joins else 0)) / w_in,
                    0.3 * k / h, transform=fig.transFigure, facecolor=DEL_BG if kind == "del" else INS_BG,
                    edgecolor="none", zorder=0))
            fig.text(x / w_in, yv / h, w, fontsize=fs, family=SERIF, color=color, va="baseline", zorder=2)
            if kind == "del":
                fig.add_artist(matplotlib.lines.Line2D([x / w_in, (x + ww) / w_in], [(yv + 0.055 * k) / h] * 2,
                                                       color=DEL_FG, lw=1.2, transform=fig.transFigure))
            if kind == "ins":
                fig.add_artist(matplotlib.lines.Line2D([x / w_in, (x + ww) / w_in], [(yv - 0.06 * k) / h] * 2,
                                                       color=INS_FG, lw=1.2, transform=fig.transFigure))
            x += ww + space
    save(fig, name)


pfas = paras[(paras.rule == "pfas") & paras.revised & paras.best_final_text.ne("") & ~paras.text.str.startswith("[Table]")]
notes = []
for name, lo_n, hi_n, lo_r, w_in, fs in [("redline_example", 150, 700, 0.3, 10.5, 15),  # longer, for the report
                                         ("redline_example_slide", 120, 330, 0.35, 7.6, 20)]:  # short, for a slide
    ex = (pfas[pfas.n_chars.between(lo_n, hi_n) & pfas.best_ratio.between(lo_r, 0.72)]
          .sort_values(["cite_attention", "attention"], ascending=False).iloc[0])
    redline(ex.text, ex.best_final_text, name, w_in, fs)
    notes.append(f"{name}: PFAS rule, § {ex.section}: kept {ex.best_ratio:.0%} of its wording (rewritten). "
                 f"Cited by {int(ex.cite_attention)} commenters by section number; {int(ex.attention)} commenters' "
                 "wording matched it.")
Path(OUT / "redline_example.txt").write_text("\n".join(notes) + "\n")
print((OUT / "redline_example.txt").read_text())


# ---------------------------------------------------------------------------------------------------------------
# Slide versions. Sized in slide pixels (1920 x 1080 slide): figure inches = pixels / 72, so a 40-pt label is 40 px
# on the slide, the size 20-pt text has on a standard 13.3-inch slide (the course minimum). Placed at the stated
# pixel width in Canva. Short rule names keep labels legible at that size.
SLIDE_PT = 40
TINY = {"pfas": "PFAS", "vehicles": "Cars", "trucks": "Trucks", "coal_ash": "Coal ash",
        "methylene_chloride": "Methylene chloride"}
OFFICE = {"pfas": "Water", "vehicles": "Air", "trucks": "Air", "coal_ash": "Land & Emergency",
          "methylene_chloride": "Chemical Safety"}


def px(w: int, h: int) -> tuple[float, float]:
    return w / 72, h / 72


def slide_axes_style(ax):
    ax.tick_params(labelsize=SLIDE_PT, length=0, pad=10)
    ax.xaxis.label.set_size(SLIDE_PT)
    ax.yaxis.label.set_size(SLIDE_PT)


# Data slide: the five rules (1640 px wide)
rows = [[TINY[k], OFFICE[k], f"{sim[k]['n']:,}", f"{distinct[k]:,}", f"{people[k]:,}"] for k in ORDER]
rows.append(["All five", "", f"{sum(sim[k]['n'] for k in ORDER):,}", f"{comments.commenter.nunique():,}",
             f"{people.sum():,}"])
ruled_table(rows, ["Rule", "EPA office", "Paragraphs", "Commenters", "People"], "slide_rules_table",
            ["left", "left", "right", "right", "right"], bold={(len(rows) - 1, c) for c in range(5)},
            col_w=[0.24, 0.24, 0.18, 0.19, 0.15], width=1640 / 72, row_h=64 / 72, fs=SLIDE_PT)

# Data-analysis slide: who the "people" are (860 x 620 px)
share = camp / people.reindex(ORDER)
fig, ax = plt.subplots(figsize=px(860, 620))
yy = np.arange(len(ORDER))[::-1]
ax.barh(yy, camp / 1000, color=NAVY, height=0.62, label="campaign letters")
ax.barh(yy, other / 1000, left=camp / 1000, color=NAVY_LIGHT, height=0.62, label="own filings")
for yi, k in zip(yy, ORDER):
    ax.text(people[k] / 1000 + 3, yi, f"{share[k]:.0%}", va="center", fontsize=SLIDE_PT, color=INK)
ax.set_yticks(yy, [TINY[k].replace(" chloride", "\nchloride") for k in ORDER])
ax.set_xlim(0, people.max() / 1000 * 1.32)
ax.set_xticks([0, 50, 100])
ax.set_xlabel("People who commented (thousands)")
ax.spines["left"].set_visible(False)
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
slide_axes_style(ax)
ax.legend(loc="lower right", frameon=False, fontsize=SLIDE_PT, handlelength=1, borderaxespad=0)
save(fig, "slide_people_vs_commenters", dpi=144)

# Results slide: matcher accuracy table (1640 px wide)
rows, bold = [], set()
for i, k in enumerate(ORDER):
    accs = [ev[k][m]["acc@1"] for m, _ in METHODS]
    rows.append([TINY[k]] + [f"{a:.2f} ± {ev[k][m + '_sd']['acc@1']:.2f}" for a, (m, _) in zip(accs, METHODS)])
    bold |= {(i, j + 1) for j, a in enumerate(accs) if a == max(accs)}
ruled_table(rows, ["First guess right", "Random", "Keyword", "Meaning", "Combined"], "slide_matcher_accuracy",
            ["left", "right", "right", "right", "right"], bold=bold, col_w=[0.28, 0.18, 0.18, 0.18, 0.18],
            width=1640 / 72, row_h=62 / 72, fs=SLIDE_PT)

# Results slide: were commented paragraphs rewritten more often? (1640 x 540 px)
keys = ["all"] + ORDER
labels = ["All five rules"] + [TINY[k] for k in ORDER]
fig, axes = plt.subplots(1, 2, figsize=px(1640, 540), sharey=True)
for ax, (m, title) in zip(axes, [("similarity", "Wording matched"), ("citation", "Section cited")]):
    yv = np.arange(len(keys))[::-1]
    for yi, k in zip(yv, keys):
        v = res["measures"][m][k].get("rr_any_vs_none")
        if not v:
            ax.text(1, yi, "n/a", ha="center", va="center", fontsize=SLIDE_PT, color=GRAY, style="italic",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
            continue
        color = NAVY if (v["lo"] > 1 or v["hi"] < 1) else GRAY
        lo, hi = max(v["lo"], LO), min(v["hi"], HI)
        ax.plot([lo, hi], [yi, yi], color=color, lw=5, solid_capstyle="butt")
        if v["hi"] > HI:
            ax.annotate("", xy=(HI * 1.06, yi), xytext=(HI * 0.8, yi), arrowprops=dict(arrowstyle="-|>", color=color,
                                                                                     lw=4, mutation_scale=40))
        ax.plot(v["rr"], yi, "D" if k == "all" else "o", color=color, ms=22, mec="white", mew=2)
        ax.text(min(v["hi"], HI) * (1.3 if v["hi"] > HI else 1.1), yi, f"{v['rr']:.1f}×", va="center",
                fontsize=SLIDE_PT, color=color, fontweight="bold" if k == "all" else "normal")
    ax.axvline(1, color=MUTED, lw=2, ls=(0, (6, 6)))
    ax.set_xscale("log")
    ax.set_xlim(LO, HI * 2.6)
    ax.set_xticks([0.25, 1, 4], ["0.25", "1", "4"])
    ax.minorticks_off()
    ax.set_xlabel("× as often (95% range)")
    ax.set_title(title, loc="left", fontsize=SLIDE_PT, fontweight="bold", color=INK, pad=14)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(keys) - 0.4)
    slide_axes_style(ax)
axes[0].set_yticks(np.arange(len(keys))[::-1], labels)
axes[0].get_yticklabels()[0].set_fontweight("bold")
fig.tight_layout(w_pad=2)
save(fig, "slide_rewrite_ratios", dpi=144)

# Case-study slide: sensitivity to the rewrite cutoff (800 x 560 px)
fig, ax = plt.subplots(figsize=px(800, 560))
for m, color, band in [("similarity", NAVY, NAVY_LIGHT), ("citation", GRAY, "#eceef1")]:
    ax.fill_between(sens.t, sens[f"{m}_lo"], sens[f"{m}_hi"], color=band, alpha=0.55, lw=0)
    ax.plot(sens.t, sens[f"{m}_rr"], color=color, lw=5, marker="o", ms=14)
# labels in clear space: wording matched above its band, section cited below the 1x line
ax.text(0.905, 4.6, "wording matched", ha="right", va="center", fontsize=SLIDE_PT, color=NAVY, fontweight="bold")
ax.text(0.905, 0.62, "section cited", ha="right", va="center", fontsize=SLIDE_PT, color=GRAY, fontweight="bold")
ax.axhline(1, color=MUTED, lw=2, ls=(0, (6, 6)))
ax.axvline(0.75, color=MUTED, lw=2, ls=":")
ax.text(0.755, 3.3, "used", fontsize=SLIDE_PT, color=MUTED, va="center")
ax.set_yscale("log")
ax.set_ylim(0.52, 5.8)
ax.set_yticks([1, 2, 4], ["1×", "2×", "4×"])
ax.minorticks_off()
ax.set_xticks([0.6, 0.7, 0.8, 0.9], ["60%", "70%", "80%", "90%"])
ax.set_xlim(0.58, 0.92)
ax.set_xlabel("“Rewritten” cutoff (wording kept)")
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
slide_axes_style(ax)
save(fig, "slide_threshold_sensitivity", dpi=144)

# Case-study slide: the short redline at slide size (800 px wide)
ex = (pfas[pfas.n_chars.between(120, 330) & pfas.best_ratio.between(0.35, 0.72)]
      .sort_values(["cite_attention", "attention"], ascending=False).iloc[0])
redline(ex.text, ex.best_final_text, "slide_redline", w_in=800 / 72, fs=SLIDE_PT)

# Backup slide: full matcher table with sample sizes (1640 px wide)
rows, bold = [], set()
for i, k in enumerate(ORDER):
    accs = [ev[k][m]["acc@1"] for m, _ in METHODS]
    rows.append([TINY[k]] + [f"{a:.2f} ± {ev[k][m + '_sd']['acc@1']:.2f}" for a, (m, _) in zip(accs, METHODS)]
                + [f"{ev[k]['n_labeled_chunks']} / {ev[k]['n_labeled_comments']}"])
    bold |= {(i, j + 1) for j, a in enumerate(accs) if a == max(accs)}
ruled_table(rows, ["First guess right", "Random", "Keyword", "Meaning", "Combined", "Passages / comments"],
            "slide_matcher_full", ["left", "right", "right", "right", "right", "right"], bold=bold,
            col_w=[0.22, 0.13, 0.13, 0.13, 0.14, 0.25], width=1640 / 72, row_h=62 / 72, fs=SLIDE_PT - 4)

# Backup slide: did it matter who commented? Rule-adjusted ratio by commenter group (1640 x 560 px)
GROUPS4 = [("regulated_industry", "Industry"), ("government", "Government"), ("advocacy", "Advocacy"),
           ("individual", "Individuals")]
fig, axes = plt.subplots(1, 2, figsize=px(1640, 560), sharey=True)
for ax, (m, title) in zip(axes, [("similarity", "Wording matched"), ("citation", "Section cited")]):
    yv = np.arange(len(GROUPS4))[::-1]
    for yi, (t, _) in zip(yv, GROUPS4):
        v = res["measures"][m]["all"].get(f"rate_if_{t}")
        if not v:
            ax.text(1, yi, "n/a", ha="center", va="center", fontsize=SLIDE_PT, color=GRAY, style="italic")
            continue
        color = NAVY if (v["rr_lo"] > 1 or v["rr_hi"] < 1) else GRAY
        ax.plot([v["rr_lo"], v["rr_hi"]], [yi, yi], color=color, lw=5, solid_capstyle="butt")
        ax.plot(v["rr"], yi, "o", color=color, ms=22, mec="white", mew=2)
        ax.text(v["rr_hi"] * 1.06, yi, f"{v['rr']:.2f}×", va="center", fontsize=SLIDE_PT, color=color)
    ax.axvline(1, color=MUTED, lw=2, ls=(0, (6, 6)))
    ax.set_xscale("log")
    ax.set_xlim(0.5, 3.2)
    ax.set_xticks([0.5, 1, 2], ["0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlabel("× as often (95% range)")
    ax.set_title(title, loc="left", fontsize=SLIDE_PT, fontweight="bold", color=INK, pad=14)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(GROUPS4) - 0.4)
    slide_axes_style(ax)
axes[0].set_yticks(np.arange(len(GROUPS4))[::-1], [lab for _, lab in GROUPS4])
fig.tight_layout(w_pad=2)
save(fig, "slide_group_ratios", dpi=144)
