"""Tables, further macros and statement checks of Paper A (imported by code/sa_report.py).

Every number that a table prints is taken from a macro of sa_report.py through T(), so that
the tables, the text and the check script (check_numbers_A.py) share one source. Tables are
written to manuscript/table_*.tex. A cell whose runs do not exist is printed as "--".
The statements of the article that can be tested mechanically are registered with claim()
in code/sa_claims.py, which this module imports at its end.
"""
import json
import os

import pandas as pd

import sa_report as R

T, put, claim, V, num, numb, pct, intc = R.T, R.put, R.claim, R.V, R.num, R.numb, R.pct, R.intc
A_RES, A_MS, MAC = R.A_RES, R.A_MS, R.MAC
REF = "20000"
SMALL = ["50", "100", "200"]
SIZES = ["50", "100", "200", "500", "1000", "2000", "5000", "10000", "20000", "full"]
NLAB = {"50": "50", "100": "100", "200": "200", "500": "500", "1000": "1{,}000", "2000": "2{,}000", "5000": "5{,}000",
        "10000": "10{,}000", "20000": "20{,}000", "full": "50{,}000"}
EV = [("yelp", "test", "Yelp"), ("amazon", "test", "Amazon"), ("tweets", "idtest", "Tweets-ID"), ("tweets", "test", "Tweets-official")]
EV5 = [("yelp", "test", "Yelp"), ("amazon", "test", "Amazon"), ("yelp20", "test", "Yelp-20"), ("amazon20", "test", "Amazon-20"),
       ("tweets", "idtest", "Tweets-ID")]
LEARNED = ["NB", "LR", "LR-count", "MLP", "MiniLM-LR"]
BOW = ["NB", "LR", "MLP"]
EV3 = [("yelp", "test", "Yelp"), ("amazon", "test", "Amazon"), ("tweets", "idtest", "Tweets-ID")]
SHORT = {"Tweets-official": "Tweets-off."}  # for the widest tables (explained in their captions)
MODEL_ORDER = ["NB", "LR", "MLP", "MiniLM-LR", "LR-count"]  # the order in which code/sa_bootstrap.py forms "first minus second" contrasts


def write(name, lines):
    open(os.path.join(A_MS, name), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def has(key):
    return key in MAC


def dci(name, sign=1):
    """Contrast as 'd [lo, hi]' (or '--'); sign = -1 prints the reversed contrast."""
    if not has(f"d@{name}"):
        return "--"
    if sign == 1:
        return f"{T('d@' + name)} [{T('dlo@' + name)}, {T('dhi@' + name)}]"
    return f"{T('d@-' + name)} [{T('dlo@-' + name)}, {T('dhi@-' + name)}]"


def model_contrast(a, c, rest):
    """Name and sign of the stored contrast for 'a minus c' (the bootstrap stores one order of every pair)."""
    if MODEL_ORDER.index(a) < MODEL_ORDER.index(c):
        return f"{a}-{c}@{rest}", 1
    return f"{c}-{a}@{rest}", -1


def mci(a, c, rest):
    name, sign = model_contrast(a, c, rest)
    return dci(name, sign)


def pm(key_mean, key_sd):
    if not has(key_mean):
        return "--"
    return T(key_mean) + (f" $\\pm$ {T(key_sd)}" if has(key_sd) else "")


def b(domain, n, model, es, exp="curve", ngram=None, level="none"):
    if ngram is None:
        ngram = "emb" if model == "MiniLM-LR" else "1"
    return R.body(domain, n, model, es, exp, ngram, level)


# ====================================================================== data card (Table 1)
card = R.card
_all = float(card.loc["tweets", ["train_pool", "idtest", "idtest_duplicates_removed"]].sum())
put("card@tweets@alltrain", _all, intc(_all))
lines = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{Documents} & \\multicolumn{2}{c}{Tokens per document} & & Positive (\\%) \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(l){8-8}",
         "Domain & training pool & validation & test & mean & median & Vocabulary & pool / test \\\\", "\\midrule"]
for d, lab in (("yelp", "Yelp"), ("amazon", "Amazon")):
    lines.append(f"{lab} & {T(f'card@{d}@train_pool')} & {T(f'card@{d}@val')} & {T(f'card@{d}@test')} & {T(f'card@{d}@mean_tokens')} & "
                 f"{T(f'card@{d}@median_tokens')} & {T(f'card@{d}@vocab_pool')} & {T(f'card@{d}@pos_rate_train')} / {T(f'card@{d}@pos_rate_test')} \\\\")
lines.append(f"Tweets-ID & {T('card@tweets@train_pool')} & {T('card@tweets@val')} & {T('card@tweets@idtest')} & {T('card@tweets@mean_tokens')} & "
             f"{T('card@tweets@median_tokens')} & {T('card@tweets@vocab_pool')} & {T('card@tweets@pos_rate_train')} / {T('card@tweets@pos_rate_idtest')} \\\\")
lines.append(f"Tweets-official & \\multicolumn{{2}}{{c}}{{(as Tweets-ID)}} & {T('card@tweets@test')} & {T('card@tweets@mean_tokens_test')} & "
             f"-- & -- & {T('card@tweets@pos_rate_train')} / {T('card@tweets@pos_rate_test')} \\\\")
for d, lab in (("yelp20", "Yelp-20"), ("amazon20", "Amazon-20")):
    lines.append(f"{lab} & {T(f'card@{d}@train_pool')} & {T(f'card@{d}@val')} & {T(f'card@{d}@test')} & {T(f'card@{d}@mean_tokens')} & "
                 f"{T(f'card@{d}@median_tokens')} & {T(f'card@{d}@vocab_pool')} & {T(f'card@{d}@pos_rate_train')} / {T(f'card@{d}@pos_rate_test')} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("table_datacard.tex", lines)

# ====================================================================== grids and selected values (Table 2)
GRID_TXT = {"NB": "$\\alpha\\in\\{0.01, 0.03, 0.1, 0.3, 1, 3\\}$", "LR": "$C\\in\\{0.1, 0.3, 1, 3, 10, 30\\}$",
            "LR-count": "$C\\in\\{0.01, 0.03, 0.1, 0.3, 1, 3\\}$",
            "MLP": "1, 2 or 3 layers $\\times$ 128 or 256 units",
            "MiniLM-LR": "$C\\in\\{0.1, 0.3, 1, 3, 10, 30\\}$"}
GRID_RANGE = {"NB": (0.01, 3.0), "LR": (0.1, 30.0), "LR-count": (0.01, 3.0), "MiniLM-LR": (0.1, 30.0)}
DOMS5 = ["yelp", "amazon", "tweets", "yelp20", "amazon20"]


def sel_cell(d, mo):
    cfg = R.SEL.get(d, {}).get(mo)
    if not cfg:
        return "--"
    if mo == "MLP":
        h = cfg["hidden"]
        return f"{len(h)}$\\times${h[0]}"
    v = cfg.get("alpha", cfg.get("C"))
    lo, hi = GRID_RANGE[mo]
    return f"{v:g}" + ("*" if (v < lo * 0.999 or v > hi * 1.001) else "")


lines = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule", " & & \\multicolumn{5}{c}{Selected} \\\\", "\\cmidrule(l){3-7}",
         "Model & Grid & Yelp & Amazon & Tweets & Yelp-20 & Amazon-20 \\\\", "\\midrule"]
for mo in ("NB", "LR", "LR-count", "MLP", "MiniLM-LR"):
    lines.append(f"{mo} & {GRID_TXT[mo]} & " + " & ".join(sel_cell(d, mo) for d in DOMS5) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("table_grids.tex", lines)

# ====================================================================== reference results (Table 3)
lines = ["\\begin{tabular}{@{}l" + "cc" * 4 + "@{}}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{lab}}}" for _, _, lab in EV) + " \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}",
         "Model & " + " & ".join(["macro-F1 & AUC"] * 4) + " \\\\", "\\midrule",
         "\\multicolumn{9}{@{}l}{\\emph{20{,}000 training documents}} \\\\"]
for mo in R.MODELS:
    cells = []
    for d, es, _ in EV:
        cells += [pm(f"f1@{b(d, REF, mo, es)}", f"f1sd@{b(d, REF, mo, es)}"), T(f"auc@{b(d, REF, mo, es)}")]
    lines.append(f"{mo} & " + " & ".join(cells) + " \\\\")
lines += ["\\addlinespace", "\\multicolumn{9}{@{}l}{\\emph{Whole training pool (50{,}000 documents)}} \\\\"]
for mo in LEARNED:
    cells = []
    for d, es, _ in EV:
        if d == "tweets":
            cells += ["--", "--"]
        else:
            cells += [pm(f"f1@{b(d, 'full', mo, es)}", f"f1sd@{b(d, 'full', mo, es)}"), T(f"auc@{b(d, 'full', mo, es)}")]
    lines.append(f"{mo} & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("table_reference.tex", lines)


# ====================================================================== learning curves: differences by size (Tables 4 and 5)
def size_table(fname, blocks, evs=EV5):
    """Differences 'a minus c' by training-set size; a block is (title, a, c, variant of the metric)."""
    lines = ["\\begin{tabular}{@{}l" + "c" * len(evs) + "@{}}", "\\toprule",
             "Documents & " + " & ".join(lab for _, _, lab in evs) + " \\\\", "\\midrule"]
    for title, a, c, variant in blocks:
        lines.append(f"\\multicolumn{{{len(evs) + 1}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for n in SIZES:
            cells = [mci(a, c, f"{d}@{es}@{n}@{variant}") for d, es, _ in evs]
            if all(x == "--" for x in cells):
                continue
            lines.append(f"{NLAB[n]} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    write(fname, lines)


size_table("table_crossover.tex", [("NB $-$ LR", "NB", "LR", "f1"), ("NB $-$ LR-count (both on term counts)", "NB", "LR-count", "f1")])
size_table("table_encoder_gain.tex", [("MiniLM-LR $-$ LR", "MiniLM-LR", "LR", "f1"), ("MLP $-$ LR", "MLP", "LR", "f1")], evs=EV3)
size_table("table_encoder_gain_full.tex", [("MiniLM-LR $-$ LR", "MiniLM-LR", "LR", "f1"), ("MiniLM-LR $-$ NB", "MiniLM-LR", "NB", "f1"),
                                           ("MLP $-$ LR", "MLP", "LR", "f1")])
size_table("table_crossover_auc.tex", [("NB $-$ LR, AUC", "NB", "LR", "auc"),
                                       ("NB $-$ LR, macro-F1 at the threshold selected on validation documents", "NB", "LR", "thr")])

# full learning curves, macro-F1 +- sd (appendix)
lines = ["\\begin{tabular}{@{}ll" + "c" * 5 + "@{}}", "\\toprule", "Test set & Documents & " + " & ".join(LEARNED) + " \\\\", "\\midrule"]
for d, es, lab in EV5 + [("tweets", "test", "Tweets-official")]:
    first = True
    for n in SIZES:
        cells = [pm(f"f1@{b(d, n, mo, es)}", f"f1sd@{b(d, n, mo, es)}") for mo in LEARNED]
        if all(x == "--" for x in cells):
            continue
        lines.append(f"{lab if first else ''} & {NLAB[n]} & " + " & ".join(cells) + " \\\\")
        first = False
    lines.append("\\addlinespace")
lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
write("table_curves_full.tex", lines)

# ====================================================================== controls (appendix): re-tuned, thresholds
CSIZES = ["500", "1000", "2000", "5000", "10000", "20000"]
lines = ["\\begin{tabular}{@{}ll" + "c" * 6 + "@{}}", "\\toprule",
         " & & \\multicolumn{2}{c}{Selected at the reference} & \\multicolumn{2}{c}{Re-tuned in every run} & \\multicolumn{2}{c}{Validation threshold} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-8}",
         "Test set & Documents & NB & LR & NB & LR & NB & LR \\\\", "\\midrule"]
for d, es, lab in EV:
    for i, n in enumerate(CSIZES):
        cells = [T(f"f1@{b(d, n, 'NB', es)}"), T(f"f1@{b(d, n, 'LR', es)}"),
                 T(f"f1@{b(d, n, 'NB', es, 'curve_retuned')}"), T(f"f1@{b(d, n, 'LR', es, 'curve_retuned')}"),
                 T(f"f1thr@{b(d, n, 'NB', es)}"), T(f"f1thr@{b(d, n, 'LR', es)}")]
        lines.append(f"{lab if i == 0 else ''} & {NLAB[n]} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
write("table_controls.tex", lines)

# ---------------------------------------------------------------------- small-sample sensitivity (appendix)
S = R.S
sp_rows = S[S.experiment == "small_path"]
if len(sp_rows):
    lines = ["\\begin{tabular}{@{}ll" + "ccc" * 2 + "@{}}", "\\toprule",
             " & & \\multicolumn{3}{c}{NB} & \\multicolumn{3}{c}{LR} \\\\", "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}",
             "Test set & Documents & selected & best & worst & selected & best & worst \\\\", "\\midrule"]
    for d, es, lab in EV5:
        for i, n in enumerate(SMALL):
            cells = []
            for mo in ("NB", "LR", "LR-count"):
                g = sp_rows[(sp_rows.domain == d) & (sp_rows.n == n) & (sp_rows.model == mo) & (sp_rows.evalset == es)]
                if not len(g):
                    if mo != "LR-count":
                        cells += ["--"] * 3
                    continue
                g = g.sort_values("macro_f1_mean")
                best, worst = g.iloc[-1], g.iloc[0]
                put(f"sp@{d}@{n}@{mo}@best", 100 * best.macro_f1_mean, pct(best.macro_f1_mean))
                put(f"sp@{d}@{n}@{mo}@worst", 100 * worst.macro_f1_mean, pct(worst.macro_f1_mean))
                put(f"sp@{d}@{n}@{mo}@bestcfg", float(best.level.split("=")[1]), best.level.split("=")[1])
                if mo != "LR-count":
                    cells += [T(f"f1@{b(d, n, mo, es)}"), f"{T(f'sp@{d}@{n}@{mo}@best')} ({T(f'sp@{d}@{n}@{mo}@bestcfg')})",
                              T(f"sp@{d}@{n}@{mo}@worst")]
            lines.append(f"{lab if i == 0 else ''} & {NLAB[n]} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    write("table_smallpath.tex", lines)
    for d, es, lab in EV5:
        for n in SMALL:
            if has(f"sp@{d}@{n}@NB@best") and has(f"sp@{d}@{n}@LR@best"):
                for tag, v in (("NBbest-LRsel", V(f"sp@{d}@{n}@NB@best") - V(f"f1@{b(d, n, 'LR', es)}")),
                               ("NBbest-LRbest", V(f"sp@{d}@{n}@NB@best") - V(f"sp@{d}@{n}@LR@best")),
                               ("NBbest-LRworst", V(f"sp@{d}@{n}@NB@best") - V(f"sp@{d}@{n}@LR@worst")),
                               ("NBworst-LRbest", V(f"sp@{d}@{n}@NB@worst") - V(f"sp@{d}@{n}@LR@best"))):
                    put(f"sp@{d}@{n}@{tag}", v, numb(v))

# ---------------------------------------------------------------------- the MLP and its training budget (appendix)
lines = ["\\begin{tabular}{@{}ll" + "c" * 5 + "@{}}", "\\toprule",
         " & & \\multicolumn{2}{c}{Budget in updates} & \\multicolumn{2}{c}{Budget in epochs} & \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
         "Test set & Documents & macro-F1 & updates & early stopping & no early stopping & LR \\\\", "\\midrule"]
for d, es, lab in EV:
    for i, n in enumerate(["500", "1000", "2000", "5000", "10000"]):
        cells = [pm(f"f1@{b(d, n, 'MLP', es)}", f"f1sd@{b(d, n, 'MLP', es)}"), T(f"mlpupdates@{d}@{n}"),
                 pm(f"f1@{b(d, n, 'MLP', es, 'curve_mlp_epochs')}", f"f1sd@{b(d, n, 'MLP', es, 'curve_mlp_epochs')}"),
                 pm(f"f1@{b(d, n, 'MLP', es, 'curve_mlp_epochs-nostop')}", f"f1sd@{b(d, n, 'MLP', es, 'curve_mlp_epochs-nostop')}"),
                 T(f"f1@{b(d, n, 'LR', es)}")]
        lines.append(f"{lab if i == 0 else ''} & {NLAB[n]} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
write("table_mlpbudget.tex", lines)


# ====================================================================== the official tweet split as a shift (Table 6)
def TW(mo, es):
    return b("tweets", REF, mo, es)


lines = ["\\begin{tabular}{@{}l" + "c" * 9 + "@{}}", "\\toprule",
         " & \\multicolumn{4}{c}{Macro-F1} & \\multicolumn{2}{c}{AUC} & Predicted & \\multicolumn{2}{c}{After prior correction} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(l){9-10}",
         "Model & (a) & (b) & (c) & (d) & ID & official & positive (\\%) & (b) & (d) \\\\", "\\midrule"]
for mo in LEARNED:
    lines.append(f"{mo} & {T('f1@' + TW(mo, 'idtest'))} & {T('f1ls@' + TW(mo, 'idtest'))} & {T('f1rw@' + TW(mo, 'test'))} & {T('f1@' + TW(mo, 'test'))} & "
                 f"{T('auc@' + TW(mo, 'idtest'))} & {T('auc@' + TW(mo, 'test'))} & {T('pp@' + TW(mo, 'test'))} & "
                 f"{T('f1emls@' + TW(mo, 'idtest'))} & {T('f1em@' + TW(mo, 'test'))} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("table_shift.tex", lines)

# class weights on the tweets (appendix)
lines = ["\\begin{tabular}{@{}l" + "cc" * 4 + "@{}}", "\\toprule",
         " & \\multicolumn{4}{c}{Tweets-ID} & \\multicolumn{4}{c}{Tweets-official} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
         " & \\multicolumn{2}{c}{2{,}000 documents} & \\multicolumn{2}{c}{20{,}000 documents} & \\multicolumn{2}{c}{2{,}000 documents} & \\multicolumn{2}{c}{20{,}000 documents} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}",
         "Model & plain & weighted & plain & weighted & plain & weighted & plain & weighted \\\\", "\\midrule"]
for mo in ("NB", "LR", "MLP", "MiniLM-LR"):
    cells = []
    for es in ("idtest", "test"):
        for n in ("2000", REF):
            cells += [T(f"f1@{b('tweets', n, mo, es)}"), T(f"f1@{b('tweets', n, mo, es, 'curve_balanced')}")]
    lines.append(f"{mo} & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("table_balanced.tex", lines)

# ====================================================================== bigrams (Table 7)
lines = ["\\begin{tabular}{@{}lll" + "c" * 3 + "@{}}", "\\toprule", "Test set & Documents & Hyperparameters & NB & LR & MLP \\\\", "\\midrule"]
for d, es, lab in EV:
    first = True
    for n in ("2000", REF):
        for tag, hlab in (("", "selected"), ("retuned@", "re-tuned")):
            cells = [dci(f"bigram-unigram@{tag}{a}@{d}@{es}@{n}") for a in BOW]
            lines.append(f"{SHORT.get(lab, lab) if first else ''} & {NLAB[n] if tag == '' else ''} & {hlab} & " + " & ".join(cells) + " \\\\")
            first = False
    lines.append("\\addlinespace")
lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
write("table_bigram.tex", lines)

# ====================================================================== stress settings (Table 8 and appendix)
PERT = [("wd", lev, f"dropout, $p={lev}$") for lev in ("0.1", "0.2", "0.3", "0.5")] + \
       [("rare", lev, f"rare, $k={lev}$") for lev in ("2", "5", "10", "25", "50")]
f = os.path.join(A_RES, "deletion_summary.csv")
if os.path.exists(f):
    dele = pd.read_csv(f)
    dele["level"] = dele["level"].map(lambda v: f"{v:g}")
    for r in dele.itertuples(index=False):
        key = f"del@{r.model_family}@{r.domain}@{r.setting}@{r.part}@{r.kind}@{r.level}"
        put(key + "@all", 100 * r.deleted, pct(r.deleted))
        put(key + "@known", 100 * r.deleted_invocab, pct(r.deleted_invocab))
        put(key + "@empty", r.empty_after, num(r.empty_after, 1))
        put(key + "@unseenbefore", 100 * r.unseen_before, pct(r.unseen_before))


def settings_table(fname, perts):
    lines = ["\\begin{tabular}{@{}ll" + "c" * 7 + "@{}}", "\\toprule",
             " & & Deleted & \\multicolumn{2}{c}{NB} & \\multicolumn{2}{c}{LR} & \\multicolumn{2}{c}{MLP} \\\\",
             "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}",
             "Test set & Perturbation & (\\%) & test & retr. & test & retr. & test & retr. \\\\", "\\midrule"]
    for d, es, lab in EV:  # first row of a block: macro-F1 on clean text (same three training samples), from which the losses are computed
        clean = ["\\multicolumn{2}{c}{" + T(f"est@{d}@{REF}@{mo}@{es}@x=curve3") + "}" for mo in BOW]
        lines.append(f"{SHORT.get(lab, lab)} & clean text (macro-F1) & -- & " + " & ".join(clean) + " \\\\")
        for i, (kind, lev, plab) in enumerate(perts):
            share = T(f"del@bag-of-words@{d}@test-only@full_{es}@{kind}@{lev}@all")
            cells = []
            for mo in BOW:
                cells += [T(f"d@clean-to@{mo}@{d}@{es}@{kind}@{lev}@f1"), T(f"d@clean-tt@{mo}@{d}@{es}@{kind}@{lev}@f1")]
            lines.append(f" & {plab} & {share} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    write(fname, lines)


settings_table("table_settings.tex", [p for p in PERT if (p[0], p[1]) in (("wd", "0.2"), ("wd", "0.5"), ("rare", "5"), ("rare", "50"))])
settings_table("table_settings_full.tex", PERT)

lines = ["\\begin{tabular}{@{}ll" + "c" * 3 + "@{}}", "\\toprule", "Test set & Perturbation & NB & LR & MLP \\\\", "\\midrule"]
for d, es, lab in EV:
    for i, (kind, lev, plab) in enumerate(PERT):
        cells = [dci(f"tt-to@{mo}@{d}@{es}@{kind}@{lev}@f1") for mo in BOW]
        lines.append(f"{SHORT.get(lab, lab) if i == 0 else ''} & {plab} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
write("table_settings_diff.tex", lines)

for kind in ("wd", "rare"):  # counts for the text: where does retraining change macro-F1 distinguishably, and in which direction
    for d, es, lab in EV:
        names = [f"tt-to@{mo}@{d}@{es}@{k_}@{lev}@f1" for mo in BOW for (k_, lev, _) in PERT if k_ == kind]
        names = [x for x in names if has(f"d@{x}")]
        if not names:
            continue
        tag = f"ttto@{kind}@{d}@{es}"
        vals = [V(f"d@{x}") for x in names]
        put(tag + "@n", len(names), str(len(names)))
        put(tag + "@npos", sum(V(f"dlo@{x}") > 0 for x in names), str(sum(V(f"dlo@{x}") > 0 for x in names)))
        put(tag + "@nneg", sum(V(f"dhi@{x}") < 0 for x in names), str(sum(V(f"dhi@{x}") < 0 for x in names)))
        put(tag + "@min", min(vals), numb(min(vals)))
        put(tag + "@max", max(vals), numb(max(vals)))

# test-only stress on the subsets, with the encoder (appendix)
SUBP = [("wd", "0.1"), ("wd", "0.3"), ("wd", "0.5"), ("rare", "5"), ("rare", "25"), ("rare", "50"), ("rareseen", "50"), ("unseen", "")]
SUBLAB = {"wd": "dropout, $p={}$", "rare": "rare, $k={}$", "rareseen": "rare and seen, $k={}$", "unseen": "unseen{}"}
lines = ["\\begin{tabular}{@{}ll" + "c" * 4 + "@{}}", "\\toprule", "Test set & Perturbation & NB & LR & MLP & MiniLM-LR \\\\", "\\midrule"]
for d, es, lab in EV:  # first row of a block: macro-F1 on the clean subset, from which the losses are computed
    clean = [T(f"est@{d}@{REF}@{mo}@stress_{es}_clean") for mo in ("NB", "LR", "MLP")] + [T(f"est@{d}@{REF}@MiniLM-LR@stress_{es}_clean@x=enc_stress@l=stress")]
    lines.append(f"{SHORT.get(lab, lab)} & clean text (macro-F1) & " + " & ".join(clean) + " \\\\")
    for i, (kind, lev) in enumerate(SUBP):
        cells = [dci(f"loss@{mo}@{d}@{es}@{kind}@{lev}@f1") for mo in ("NB", "LR", "MLP", "MiniLM-LR")]
        lines.append(f" & {SUBLAB[kind].format(lev)} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
write("table_stress_subsets.tex", lines)

# deletion shares (appendix)
lines = ["\\begin{tabular}{@{}l" + "ccc" * 4 + "@{}}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{lab}}}" for _, _, lab in EV) + " \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-13}",
         "Perturbation & " + " & ".join(["all & known & empty"] * 4) + " \\\\", "\\midrule"]
for kind, lev, plab in PERT:
    cells = []
    for d, es, _ in EV:
        key = f"del@bag-of-words@{d}@test-only@full_{es}@{kind}@{lev}"
        cells += [T(key + "@all"), T(key + "@known"), T(key + "@empty")]
    lines.append(f"{plab} & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("table_deletion.tex", lines)

# ====================================================================== transfer (Table 9 and appendix)
PAIRS = [("yelp", "amazon", "test", "Yelp $\\to$ Amazon"), ("amazon", "yelp", "test", "Amazon $\\to$ Yelp"),
         ("yelp", "tweets", "idtest", "Yelp $\\to$ Tweets-ID"), ("amazon", "tweets", "idtest", "Amazon $\\to$ Tweets-ID"),
         ("yelp", "tweets", "test", "Yelp $\\to$ Tweets-official"), ("amazon", "tweets", "test", "Amazon $\\to$ Tweets-official"),
         ("tweets", "yelp", "test", "Tweets $\\to$ Yelp"), ("tweets", "amazon", "test", "Tweets $\\to$ Amazon")]
TM = ["NB", "LR", "MLP", "MiniLM-LR"]
lines = ["\\begin{tabular}{@{}l" + "c" * 8 + "@{}}", "\\toprule",
         " & \\multicolumn{4}{c}{Macro-F1} & \\multicolumn{4}{c}{AUC} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
         "Training $\\to$ test & " + " & ".join(TM * 2) + " \\\\", "\\midrule"]
for src, tgt, es, lab in PAIRS:
    xs = f"xdom_{tgt}_{es}"
    cells = [T(f"f1@{b(src, REF, mo, xs)}") for mo in TM] + [T(f"auc@{b(src, REF, mo, xs)}") for mo in TM]
    lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
lines += ["\\addlinespace", "\\multicolumn{9}{@{}l}{\\emph{Trained and tested in the same domain}} \\\\"]
for d, es, lab in EV:
    cells = [T(f"f1@{b(d, REF, mo, es)}") for mo in TM] + [T(f"auc@{b(d, REF, mo, es)}") for mo in TM]
    lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("table_transfer.tex", lines)

lines = ["\\begin{tabular}{@{}ll" + "c" * 6 + "@{}}", "\\toprule",
         " & & In-domain & \\multicolumn{2}{c}{Positive (\\%)} & \\multicolumn{3}{c}{Macro-F1 after} \\\\",
         "\\cmidrule(lr){4-5}\\cmidrule(l){6-8}",
         "Training $\\to$ test & Model & $-$ transfer & pred. & true & thr. & EM & true prior \\\\", "\\midrule"]
for src, tgt, es, lab in PAIRS:
    xs = f"xdom_{tgt}_{es}"
    for i, mo in enumerate(TM):
        bb = b(src, REF, mo, xs)
        cells = [dci(f"indomain-transfer@{mo}@{src}>{tgt}@{es}@f1"), T(f"pp@{bb}"), T(f"prior@{bb}"), T(f"f1thr@{bb}"), T(f"f1em@{bb}"), T(f"f1oracle@{bb}")]
        lines.append(f"{lab.replace('Tweets-official', 'Tweets-off.') if i == 0 else ''} & {mo} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
write("table_transfer_detail.tex", lines)

# ====================================================================== calibration (Table 10)
lines = ["\\begin{tabular}{@{}ll" + "c" * 4 + "@{}}", "\\toprule", "Measure & Model & " + " & ".join(lab for _, _, lab in EV) + " \\\\", "\\midrule"]
for mlab, raw, pl in (("Calibration error,", "ecepos", "eceposplatt"), ("Calibration error,", "ece", "eceplatt"), ("Brier score", "brier", "brierplatt")):
    sub = {"ecepos": "positive class", "ece": "predicted label", "brier": ""}[raw]
    for i, mo in enumerate(LEARNED):
        cells = []
        for d, es, _ in EV:
            bb = b(d, REF, mo, es)
            cells.append(f"{T(raw + '@' + bb)} / {T(pl + '@' + bb)}" if has(raw + "@" + bb) else "--")
        lines.append(f"{mlab if i == 0 else (sub if i == 1 else '')} & {mo} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
write("table_calibration.tex", lines)

# ====================================================================== errors within length strata (Table 11)
fa = os.path.join(A_RES, "error_adjusted.csv")
if os.path.exists(fa):
    ea = pd.read_csv(fa)
    ea["versus"] = ea["versus"].fillna("")
    for r in ea.itertuples(index=False):
        base = f"err@{r.domain}@{r.evalset}@{r.cue}@{r.model}" + (f"@vs={r.versus}" if r.versus else "")
        if not r.versus:
            put(base + "@with", 100 * r.err_with, pct(r.err_with))
            put(base + "@without", 100 * r.err_without, pct(r.err_without))
            put(base + "@share", 100 * r.share_with, pct(r.share_with))
            put(base + "@medwith", r.median_tokens_with, num(r.median_tokens_with, 0))
            put(base + "@medwithout", r.median_tokens_without, num(r.median_tokens_without, 0))
            put(base + "@crude", 100 * r.crude_diff, numb(100 * r.crude_diff))
            put(base + "@crudelo", 100 * r.crude_lo, numb(100 * r.crude_lo))
            put(base + "@crudehi", 100 * r.crude_hi, numb(100 * r.crude_hi))
            put(base + "@negwith", 100 * r.share_negative_with, pct(r.share_negative_with))
            put(base + "@negwithout", 100 * r.share_negative_without, pct(r.share_negative_without))
        for col, tag in (("adjusted", "adj"), ("adjusted2", "adj2")):
            if pd.notna(getattr(r, col + "_diff", float("nan"))):
                put(base + f"@{tag}", 100 * getattr(r, col + "_diff"), numb(100 * getattr(r, col + "_diff")))
                put(base + f"@{tag}lo", 100 * getattr(r, col + "_lo"), numb(100 * getattr(r, col + "_lo")))
                put(base + f"@{tag}hi", 100 * getattr(r, col + "_hi"), numb(100 * getattr(r, col + "_hi")))
                if not r.versus:
                    put(base + f"@{tag}weight", 100 * getattr(r, col + "_weight"), pct(getattr(r, col + "_weight"), 0))
    lines = ["\\begin{tabular}{@{}ll" + "c" * 3 + "@{}}", "\\toprule", " & & & \\multicolumn{2}{c}{Standardised over} \\\\", "\\cmidrule(l){4-5}",
             "Test set & Model & Crude & length & length and class \\\\", "\\midrule"]
    for cue, clab in (("neg", "Negation cue"), ("contrast", "Contrast cue")):
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{clab}}}}} \\\\")
        for d, es, lab in EV:
            for i_, mo in enumerate(TM):
                base = f"err@{d}@{es}@{cue}@{mo}"
                cells = [f"{T(base + '@' + kind)} [{T(base + '@' + kind + 'lo')}, {T(base + '@' + kind + 'hi')}]" if has(base + "@" + kind) else "--"
                         for kind in ("crude", "adj", "adj2")]
                lines.append(f"{lab if i_ == 0 else ''} & {mo} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    write("table_errors.tex", lines)

# ====================================================================== encoder input and truncation (appendix)
ft = os.path.join(A_RES, "truncation.csv")
if os.path.exists(ft):
    for r in pd.read_csv(ft).itertuples(index=False):
        base = f"trunc@{r.domain}@{r.part}@{r.form}"
        put(base + "@mean", r.mean_wp, num(r.mean_wp))
        put(base + "@median", r.median_wp, num(r.median_wp, 0))
        put(base + "@docs128", 100 * r.docs_cut_128, pct(r.docs_cut_128))
        put(base + "@docs256", 100 * r.docs_cut_256, pct(r.docs_cut_256))
        put(base + "@wp128", 100 * r.wp_cut_128, pct(r.wp_cut_128))
        put(base + "@wp256", 100 * r.wp_cut_256, pct(r.wp_cut_256))
lines = ["\\begin{tabular}{@{}l" + "c" * 4 + "@{}}", "\\toprule", "Quantity & " + " & ".join(lab for _, _, lab in EV) + " \\\\", "\\midrule",
         "\\multicolumn{5}{@{}l}{\\emph{Macro-F1 (\\%), head trained on the first 20{,}000 documents of the pool}} \\\\"]
for variant, vlab in (("256orig", "original text, 256 word pieces"), ("256joined", "joined tokens, 256 word pieces"), ("128joined", "joined tokens, 128 word pieces")):
    lines.append(f"\\quad {vlab} & " + " & ".join(T(f"f1@{b(d, REF, 'MiniLM-LR', es, 'enc_ablation', 'emb', variant)}") for d, es, _ in EV) + " \\\\")
lines += ["\\addlinespace", "\\multicolumn{5}{@{}l}{\\emph{Test documents, original text}} \\\\"]
for q, qlab in (("mean", "\\quad word pieces per document, mean"), ("median", "\\quad word pieces per document, median"),
                ("docs256", "\\quad documents cut at 256 word pieces (\\%)"), ("wp256", "\\quad word pieces cut at 256 (\\%)"),
                ("docs128", "\\quad documents cut at 128 word pieces (\\%)"), ("wp128", "\\quad word pieces cut at 128 (\\%)")):
    lines.append(f"{qlab} & " + " & ".join(T(f"trunc@{d}@{es}@orig@{q}") for d, es, _ in EV) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("table_encoder.tex", lines)

fw = os.path.join(A_RES, "errors_by_wordpieces.csv")
if os.path.exists(fw):
    for r in pd.read_csv(fw).itertuples(index=False):
        tag = r.variant if r.experiment == "enc_ablation" else "curve"
        st = {"up to 126": "short", "127 to 254": "mid", "over 254": "long"}[r.stratum]
        base = f"errwp@{r.domain}@{r.evalset}@{r.model}@{tag}@{st}"
        if pd.notna(r.error):
            put(base, 100 * r.error, pct(r.error))
            put(base + "@lo", 100 * r.lo, pct(r.lo))
            put(base + "@hi", 100 * r.hi, pct(r.hi))
        put(base + "@share", 100 * r.share_docs, pct(r.share_docs))
    lines = ["\\begin{tabular}{@{}ll" + "c" * 3 + "@{}}", "\\toprule",
             "Test set & Model & up to 126 & 127 to 254 & over 254 word pieces \\\\", "\\midrule"]
    for d, es, lab in EV[:2]:
        rowsl = [("Share of documents (\\%)", None), ("MiniLM-LR", "curve"), ("LR", "curve"), ("NB", "curve"), ("MLP", "curve")]
        for i, (mo, tag) in enumerate(rowsl):
            if tag is None:
                cells = [T(f"errwp@{d}@{es}@LR@curve@{st}@share") for st in ("short", "mid", "long")]
            else:
                cells = [f"{T(f'errwp@{d}@{es}@{mo}@{tag}@{st}')} [{T(f'errwp@{d}@{es}@{mo}@{tag}@{st}@lo')}, {T(f'errwp@{d}@{es}@{mo}@{tag}@{st}@hi')}]"
                         if has(f"errwp@{d}@{es}@{mo}@{tag}@{st}") else "--" for st in ("short", "mid", "long")]
            lines.append(f"{lab if i == 0 else ''} & {mo} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    write("table_errors_wp.tex", lines)

# ====================================================================== cost (appendix)
fc = os.path.join(A_RES, "cost.csv")
if os.path.exists(fc):
    for r in pd.read_csv(fc, dtype={"n": str}).itertuples(index=False):
        base = f"cost@{r.domain}@{r.n}@{r.model}"
        put(base + "@train", r.train_cpu, intc(round(r.train_cpu)) if r.train_cpu >= 1000 else num(r.train_cpu, 2 if r.train_cpu < 10 else (1 if r.train_cpu < 100 else 0)))
        put(base + "@fit", r.fit_cpu, num(r.fit_cpu, 2 if r.fit_cpu < 10 else 1))
        put(base + "@pred", r.predict_ms_per_1000, intc(round(r.predict_ms_per_1000)) if r.predict_ms_per_1000 >= 1000 else num(r.predict_ms_per_1000, 1 if r.predict_ms_per_1000 < 100 else 0))
        if pd.notna(r.n_features):
            put(base + "@features", r.n_features, intc(r.n_features))
    lines = ["\\begin{tabular}{@{}ll" + "cc" * 3 + "@{}}", "\\toprule",
             " & & \\multicolumn{2}{c}{Yelp} & \\multicolumn{2}{c}{Amazon} & \\multicolumn{2}{c}{Tweets} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-8}",
             "Documents & Model & train (s) & predict (ms) & train (s) & predict (ms) & train (s) & predict (ms) \\\\", "\\midrule"]
    for n in ("500", "5000", REF):
        for i, mo in enumerate(LEARNED):
            cells = []
            for d in ("yelp", "amazon", "tweets"):
                cells += [T(f"cost@{d}@{n}@{mo}@train"), T(f"cost@{d}@{n}@{mo}@pred")]
            lines.append(f"{NLAB[n] if i == 0 else ''} & {mo} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    write("table_cost.tex", lines)
ftot = os.path.join(A_RES, "cost_total.json")
if os.path.exists(ftot):
    tot = json.load(open(ftot))
    for k_, v in tot.items():
        key = "costtotal@" + k_.split(" (")[0].replace(" ", "-")
        put(key, v, intc(v) if "documents" in k_ else num(v / 3600, 1))
    cpu = sum(v for k_, v in tot.items() if "documents" not in k_)
    put("costtotal@all-hours", cpu / 3600, num(cpu / 3600, 1))

fs = os.path.join(A_RES, "shift_diagnostics.csv")
if os.path.exists(fs):
    for r in pd.read_csv(fs).itertuples(index=False):
        put(f"domauc@{r.evalset}@{r.subset}", 100 * r.auc, pct(r.auc))
fs = os.path.join(A_RES, "shift_tokens.csv")
if os.path.exists(fs):
    st = pd.read_csv(fs, keep_default_na=False)
    lines = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", " & \\multicolumn{3}{c}{Tweets that contain the token (\\%)} \\\\", "\\cmidrule(l){2-4}",
             "Token & training pool & Tweets-ID & Tweets-official \\\\", "\\midrule"]
    for r in st.itertuples(index=False):
        for col, tag in (("df_pool", "pool"), ("df_idtest", "idtest"), ("df_test", "test")):
            put(f"shifttok@{r.token}@{tag}", 100 * getattr(r, col), pct(getattr(r, col)))
        if r.rank <= 14:
            tok = str(r.token).replace("_", "\\_")
            lines.append(f"\\texttt{{{tok}}} & {T(f'shifttok@{r.token}@pool')} & {T(f'shifttok@{r.token}@idtest')} & {T(f'shifttok@{r.token}@test')} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("table_shift_tokens.tex", lines)

import sa_claims  # noqa: E402,F401  (macros that summarise several cells, and the statements of the text)
