"""Figures of Paper A.

    python code/sa_figures.py      (after sa_analysis.py, sa_bootstrap.py and sa_extra.py)

  figures/fig_curves.png       learning curves (macro-F1 against the number of training documents)
  figures/fig_nblr.png         naive Bayes minus logistic regression by training-set size, with bootstrap intervals
  figures/fig_settings.png     loss of macro-F1 under word dropout and rare-word removal in the two settings
  figures/fig_reliability.png  reliability of the positive-class probability before and after Platt scaling
The figures are also copied to manuscript/. All values are read from results/summary.csv,
results/boot_contrasts.csv and results/reliability.csv; the script draws nothing that is not in a table.
"""
import os
import pathlib
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# ---- figure style: font-size ladder, open frame, outward ticks, frameless legends, 400-dpi output
def apply_figure_style(sizes=(9, 8, 7)):
    base, secondary, tick = sizes
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": secondary, "xtick.labelsize": tick, "ytick.labelsize": tick,
        "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
        "figure.dpi": 200, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titleweight": "normal",
        "axes.titlelocation": "left", "axes.labelweight": "normal", "lines.linewidth": 1.5,
        "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    """Bold panel letter outside the top-left corner of the axes."""
    ax.text(dx, dy, letter.lower(), transform=ax.transAxes, fontweight="bold",
            fontsize=plt.rcParams["font.size"] + 1, va="bottom", ha="left")


HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_A_DIR"], "code")
ROOT = os.path.dirname(HERE)
A_RES, A_FIG, A_MS = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures"), os.path.join(ROOT, "manuscript")
os.makedirs(A_FIG, exist_ok=True)

apply_figure_style(sizes=(9, 8, 7))
# the same look without the helpers (a full page width of 7.2 in; smallest text 7 pt)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})

MODELS = ["NB", "LR", "MLP"]  # bag-of-words models, as in the figures of the article; the encoder is compared in the tables
STYLE = {"NB": dict(color="#0072B2", marker="o"), "LR": dict(color="#D55E00", marker="s"),
         "MLP": dict(color="#009E73", marker="^"), "MiniLM-LR": dict(color="#333333", marker="D")}
SIZES = ["50", "100", "200", "500", "1000", "2000", "5000", "10000", "20000", "full"]
NVAL = {s: (50000 if s == "full" else int(s)) for s in SIZES}
REF = "20000"
S = pd.read_csv(os.path.join(A_RES, "summary.csv"), dtype={"n": str, "ngram": str, "level": str})
FINAL_W, MIN_PT = 7.2, 7


def finish(fig, name):
    out = os.path.join(A_FIG, name)
    fig.savefig(out)
    print(name, "written")
    shutil.copy2(out, os.path.join(A_MS, name))
    plt.close(fig)


# ====================================================================== Figure 1: learning curves
# Methods: fig_curves.png
# 1. Every model is trained on a class-proportional sample of n documents drawn anew for each of five repetitions.
# 2. Macro-F1 at the threshold 0.5 is computed from the saved scores on the test set of the panel.
# 3. Lines join the means over the five repetitions; bands show one standard deviation over them.
# 4. Yelp-20 and Amazon-20 use the same reviews cut to their first 20 tokens; the MLP starts at 500 documents.
PANELS = [("yelp", "test", "Yelp"), ("amazon", "test", "Amazon"), ("tweets", "idtest", "Tweets-ID"),
          ("yelp20", "test", "Yelp-20"), ("amazon20", "test", "Amazon-20"), ("tweets", "test", "Tweets-official")]
c = S[(S.experiment == "curve") & (S.level == "none") & (S.ngram.isin(["1", "emb"]))]
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.5), sharex=True)
for k, (ax, (d, es, lab)) in enumerate(zip(axes.ravel(), PANELS)):
    for mo in MODELS:
        g = c[(c.domain == d) & (c.evalset == es) & (c.model == mo)].set_index("n").reindex(SIZES).dropna(subset=["macro_f1_mean"])
        if not len(g):
            continue
        x = np.array([NVAL[n] for n in g.index])
        m, sd = 100 * g.macro_f1_mean.values, 100 * g.macro_f1_std.fillna(0).values
        ax.fill_between(x, m - sd, m + sd, color=STYLE[mo]["color"], alpha=0.15, linewidth=0)
        ax.plot(x, m, label=mo, linewidth=1.2, markersize=3.2, **STYLE[mo])
    ax.set_xscale("log")
    ax.set_xticks([100, 1000, 10000])
    ax.set_xticklabels(["100", "1k", "10k"])
    ax.set_xticks([NVAL[n] for n in SIZES], minor=True)
    ax.tick_params(axis="x", which="minor", labelbottom=False, length=2)
    ax.set_title(lab)
    ax.margins(0.05)
    if k % 3 == 0:
        ax.set_ylabel("Macro-F1 (%)")
    if k >= 3:
        ax.set_xlabel("Training documents")
    panel_letter(ax, "abcdef"[k])
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.03), handlelength=2.2, columnspacing=1.6)
fig.tight_layout(rect=(0, 0, 1, 0.97))
finish(fig, "fig_curves.png")

# ====================================================================== Figure 2: naive Bayes against logistic regression
# Methods: fig_nblr.png
# 1. For every training-set size, macro-F1 of NB minus macro-F1 of LR (panel a) or of LR-count (panel b), mean over five training samples.
# 2. Error bars: 95 % percentile intervals of a bootstrap over the test documents, the same resampled documents for both models
#    and all samples (results/boot_contrasts.csv).
# 3. Yelp-20 and Amazon-20 are the reviews cut to 20 tokens; the tweets are scored on the in-distribution test set.
KC = pd.read_csv(os.path.join(A_RES, "boot_contrasts.csv")).set_index("name")
DOMS = [("yelp", "test", "Yelp", dict(color="#0072B2", marker="o", linestyle="-")),
        ("yelp20", "test", "Yelp-20", dict(color="#0072B2", marker="o", linestyle="--", markerfacecolor="white")),
        ("amazon", "test", "Amazon", dict(color="#D55E00", marker="s", linestyle="-")),
        ("amazon20", "test", "Amazon-20", dict(color="#D55E00", marker="s", linestyle="--", markerfacecolor="white")),
        ("tweets", "idtest", "Tweets-ID", dict(color="#009E73", marker="^", linestyle="-"))]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for k, (ax, other, ttl) in enumerate(zip(axes, ("LR", "LR-count"), ("NB minus LR (TF-IDF features)", "NB minus LR-count (term counts)"))):
    ax.axhline(0, color="#666666", linewidth=0.7, zorder=0)
    for d, es, lab, st in DOMS:
        names = [(n, f"NB-{other}@{d}@{es}@{n}@f1") for n in SIZES]
        names = [(n, nm) for n, nm in names if nm in KC.index]
        if not names:
            continue
        x = np.array([NVAL[n] for n, _ in names], dtype=float)
        dd = np.array([KC.loc[nm, "diff"] for _, nm in names])
        lo = np.array([KC.loc[nm, "lo"] for _, nm in names])
        hi = np.array([KC.loc[nm, "hi"] for _, nm in names])
        ax.errorbar(x, dd, yerr=[dd - lo, hi - dd], linewidth=1.1, markersize=3.2, elinewidth=0.8, capsize=1.5, label=lab, **st)
    ax.set_xscale("log")
    ax.set_xticks([100, 1000, 10000])
    ax.set_xticklabels(["100", "1k", "10k"])
    ax.set_xticks([NVAL[n] for n in SIZES], minor=True)
    ax.tick_params(axis="x", which="minor", labelbottom=False, length=2)
    ax.set_title(ttl)
    ax.set_xlabel("Training documents")
    ax.margins(0.05)
    if k == 0:
        ax.set_ylabel("Difference in macro-F1 (points)")
    panel_letter(ax, "ab"[k], dx=-0.12)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08), handlelength=2.6, columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 1, 0.97))
finish(fig, "fig_nblr.png")

# ====================================================================== Figure 3: the two stress settings
# Methods: fig_settings.png
# 1. NB, LR and the MLP are trained on 20,000 documents, three training samples.
# 2. Test-only: the models trained on clean text are scored on perturbed copies of the full test sets.
# 3. Retrained: the same perturbation is applied to training, validation and test documents and the models are trained again.
# 4. The loss is macro-F1 on clean text minus macro-F1 on perturbed text, mean over the three samples (results/boot_contrasts.csv).
K = pd.read_csv(os.path.join(A_RES, "boot_contrasts.csv")).set_index("name")
EV = [("yelp", "test", "Yelp"), ("amazon", "test", "Amazon"), ("tweets", "idtest", "Tweets-ID"), ("tweets", "test", "Tweets-official")]
KINDS = [("wd", ["0.1", "0.2", "0.3", "0.5"], "Share of words dropped"), ("rare", ["2", "5", "10", "25", "50"], "Rare-word threshold $k$")]
fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9))
for r, (kind, levels, xlab) in enumerate(KINDS):
    for col, (d, es, lab) in enumerate(EV):
        ax = axes[r, col]
        xs = np.arange(len(levels))
        for mo in ("NB", "LR", "MLP"):
            for setting, ls, mfc in (("to", "-", STYLE[mo]["color"]), ("tt", "--", "white")):
                names = [f"clean-{setting}@{mo}@{d}@{es}@{kind}@{lev}@f1" for lev in levels]
                if not all(n in K.index for n in names):
                    continue
                ax.plot(xs, [K.loc[n, "diff"] for n in names], linestyle=ls, linewidth=1.1, markersize=3.2, color=STYLE[mo]["color"],
                        marker=STYLE[mo]["marker"], markerfacecolor=mfc, label=f"{mo}, {'test-only' if setting == 'to' else 'retrained'}")
        ax.axhline(0, color="#999999", linewidth=0.6, zorder=0)
        ax.set_xticks(xs)
        ax.set_xticklabels(levels)
        ax.margins(0.08)
        if r == 0:
            ax.set_title(lab)
        if col == 0:
            ax.set_ylabel("Loss of macro-F1\n(points)")
        ax.set_xlabel(xlab)
        panel_letter(ax, "abcdefgh"[4 * r + col], dx=-0.22)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08), handlelength=2.6, columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 1, 0.97))
finish(fig, "fig_settings.png")

# ====================================================================== Figure 4: reliability
# Methods: fig_reliability.png
# 1. Reference models (20,000 training documents, five training samples).
# 2. The positive-class probability of every test document is put into ten equal-width bins.
# 3. For each bin the mean predicted probability and the share of positive documents are averaged over the samples,
#    weighted by the share of documents in the bin; bins with less than 0.5 % of the documents are not drawn.
# 4. Top row: raw scores; bottom row: after Platt scaling fitted on the validation documents of each run.
rel = pd.read_csv(os.path.join(A_RES, "reliability.csv"))
fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True, sharey=True)
for r, (variant, vlab) in enumerate((("raw", "Raw scores"), ("platt", "After Platt scaling"))):
    for col, (d, es, lab) in enumerate(EV):
        ax = axes[r, col]
        ax.plot([0, 1], [0, 1], color="#999999", linewidth=0.7, zorder=0)
        for mo in MODELS:
            g = rel[(rel.domain == d) & (rel.evalset == es) & (rel.model == mo) & (rel.variant == variant) & (rel.share >= 0.005)].sort_values("bin")
            if len(g):
                ax.plot(g.mean_p, g.frac_pos, linewidth=1.1, markersize=3.0, label=mo, **STYLE[mo])
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_aspect("equal")
        if r == 0:
            ax.set_title(lab)
        if col == 0:
            ax.set_ylabel(f"{vlab}\nshare positive")
        if r == 1:
            ax.set_xlabel("Predicted probability")
        panel_letter(ax, "abcdefgh"[4 * r + col], dx=-0.2)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.05), handlelength=2.2, columnspacing=1.6)
fig.tight_layout(rect=(0, 0, 1, 0.97))
finish(fig, "fig_reliability.png")
print("figures written to", A_FIG)
