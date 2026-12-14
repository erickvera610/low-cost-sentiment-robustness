"""Result macros and tables of Paper A.

    python code/sa_report.py      (after sa_analysis.py, sa_bootstrap.py and sa_extra.py)

Every number in the article is printed from a macro that this script writes to
manuscript/results_macros.tex, or from a table that it writes to manuscript/table_*.tex with
the same values. The complete list of candidate macros goes to results/macros_all.json; the
TeX file holds those that the text or a table uses. The script stops if the text uses a
macro that does not exist, and it evaluates the statements of the article that can be
checked mechanically (results/claims.csv).

Macro names
  <metric>@<domain>@<n>@<model>@<evaluation set>[@x=<experiment>][@g=2][@l=<level>]
      mean over seeds of a metric (the experiment is omitted for the learning curves, the
      feature set for unigrams or embeddings, the level when there is none); metrics:
      f1, f1sd, acc, auc, aucsd, pp (share predicted positive), ece, ecepos, brier,
      f1rw, f1ls, f1thr, f1platt, f1em, f1oracle, f1emls, f1oraclels, prem, premls,
      eceplatt, eceposplatt, eceposem, oov, pprw, ppls, ppem
  lo@..., hi@...   bounds of the 95 % bootstrap interval of a cell, with @v=<variant> for a
                   variant other than macro-F1 at the threshold 0.5
  d@<contrast>, dlo@<contrast>, dhi@<contrast>, dp@<contrast>   a contrast of
                   results/boot_contrasts.csv: estimate, interval bounds, bootstrap p-value
  card@..., sel@..., nfeat@..., mlp...@...   data card, selected hyperparameters, feature
                   counts and training log of the MLP; further families are defined in
                   code/sa_tables.py
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_A_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import sa_analysis as AN  # noqa: E402

A_RES = AN.A_RES
A_MS = os.path.join(ROOT, "manuscript")
MAC = {}
REF = "20000"
MAIN = AN.MAIN
DNAME = {"yelp": "Yelp", "amazon": "Amazon", "tweets": "Tweets", "yelp20": "Yelp-20", "amazon20": "Amazon-20"}
MODELS = ["Majority", "NB", "LR", "LR-count", "MLP", "MiniLM-LR"]


# ------------------------------------------------------------------ number formats
def num(x, d=1):
    """A number with d decimals and a typographic minus sign."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def numb(x, d=1):
    """Like num, with more decimals when a non-zero value would print as zero (interval bounds, differences)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    for dd in (d, d + 1, d + 2):
        if float(f"{x:.{dd}f}") != 0 or x == 0:
            return num(x, dd)
    return num(x, d + 2)


def pct(x, d=1):
    return num(100 * x, d)


def pval(p):
    return "$<$0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")


def intc(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


def body(domain, n, model, es, exp="curve", ngram="1", level="none"):
    b = f"{domain}@{n}@{model}@{es}"
    if exp != "curve":
        b += f"@x={exp}"
    if str(ngram) == "2":
        b += "@g=2"
    if str(level) != "none":
        b += f"@l={level}"
    return b


# ------------------------------------------------------------------ metric cells
S = AN.load_summary()
PCT = {"f1": "macro_f1", "acc": "accuracy", "auc": "auc", "pp": "pred_pos", "f1rw": "macro_f1_rw", "f1ls": "macro_f1_ls",
       "f1thr": "macro_f1_thr", "f1platt": "macro_f1_platt", "f1em": "macro_f1_em", "f1oracle": "macro_f1_oracle",
       "f1emls": "macro_f1_em_ls", "f1oraclels": "macro_f1_oracle_ls", "prem": "prior_em", "premls": "prior_em_ls",
       "oov": "oov_rate", "pprw": "pred_pos_rw", "ppls": "pred_pos_ls", "ppem": "pred_pos_em", "ppthr": "pred_pos_thr",
       "pporacle": "pred_pos_oracle", "accrw": "accuracy_rw", "prior": "pos_rate"}
RAW = {"ece": "ece", "ecepos": "ece_pos", "brier": "brier", "eceplatt": "ece_platt", "eceposplatt": "ece_pos_platt",
       "brierplatt": "brier_platt", "eceposem": "ece_pos_em", "eceposoracle": "ece_pos_oracle", "thr": "thr"}
VAL = {}  # numeric values behind the macros (for tables, claims and the check script)


def put(key, value, text):
    MAC[key] = text
    VAL[key] = None if value is None or (isinstance(value, float) and np.isnan(value)) else float(value)


for r in S.itertuples(index=False):
    b = body(r.domain, r.n, r.model, r.evalset, r.experiment, r.ngram, r.level)
    for short, col in PCT.items():
        v = getattr(r, col + "_mean", np.nan)
        if pd.notna(v):
            put(f"{short}@{b}", 100 * v, pct(v))
    for short, col in RAW.items():
        v = getattr(r, col + "_mean", np.nan)
        if pd.notna(v):
            put(f"{short}@{b}", v, num(v, 3))
    for short, col in (("f1sd", "macro_f1"), ("aucsd", "auc"), ("f1rwsd", "macro_f1_rw"), ("f1thrsd", "macro_f1_thr"), ("f1lssd", "macro_f1_ls")):
        v = getattr(r, col + "_std", np.nan)
        if pd.notna(v):
            put(f"{short}@{b}", 100 * v, pct(v))
    put(f"seeds@{b}", r.macro_f1_count, str(int(r.macro_f1_count)))

# ------------------------------------------------------------------ bootstrap cells and contrasts
fc, fk = os.path.join(A_RES, "boot_cells.csv"), os.path.join(A_RES, "boot_contrasts.csv")
BC = pd.read_csv(fc, dtype={"n": str, "ngram": str, "level": str}) if os.path.exists(fc) else pd.DataFrame()
BK = pd.read_csv(fk) if os.path.exists(fk) else pd.DataFrame()
for r in BC.itertuples(index=False):
    b = body(r.domain, r.n, r.model, r.evalset, r.experiment, r.ngram, r.level) + ("" if r.variant == "f1" else f"@v={r.variant}")
    put(f"est@{b}", r.estimate, num(r.estimate))
    put(f"lo@{b}", r.lo, num(r.lo))
    put(f"hi@{b}", r.hi, num(r.hi))
for r in BK.itertuples(index=False):
    put(f"d@{r.name}", r.diff, numb(r.diff))
    put(f"dlo@{r.name}", r.lo, numb(r.lo))
    put(f"dhi@{r.name}", r.hi, numb(r.hi))
    put(f"dp@{r.name}", r.p_boot, pval(r.p_boot))
    # the same contrast with its sign reversed ("-name"), for sentences and tables that state it the other way round
    put(f"d@-{r.name}", -r.diff, numb(-r.diff))
    put(f"dlo@-{r.name}", -r.hi, numb(-r.hi))
    put(f"dhi@-{r.name}", -r.lo, numb(-r.lo))
K = BK.set_index("name") if len(BK) else BK


def excl0(name):
    """True if the 95 % interval of a contrast excludes zero (None if the contrast does not exist)."""
    if not len(K) or name not in K.index:
        return None
    return bool(K.loc[name, "lo"] > 0 or K.loc[name, "hi"] < 0)


def D(name):
    """Estimate of a contrast (None if it does not exist)."""
    return float(K.loc[name, "diff"]) if len(K) and name in K.index else None


# ------------------------------------------------------------------ data card, selected hyperparameters, feature counts
card = pd.read_csv(os.path.join(A_RES, "data_card.csv")).set_index("domain")
for d, r in card.iterrows():
    for f in ("train_pool", "val", "test", "idtest", "vocab_pool", "idtest_duplicates_removed"):
        put(f"card@{d}@{f}", r[f], intc(r[f]))
    for f in ("pos_rate_train", "pos_rate_val", "pos_rate_test", "pos_rate_idtest"):
        put(f"card@{d}@{f}", 100 * r[f], pct(r[f]))
    for f in ("mean_tokens", "median_tokens", "mean_tokens_val", "mean_tokens_test", "mean_tokens_idtest"):
        put(f"card@{d}@{f}", r[f], num(r[f]))
SEL = {}
for d in AN.ALL:
    f = os.path.join(A_RES, f"selected_{d}.json")
    if os.path.exists(f):
        SEL[d] = json.load(open(f))
        for mo, cfg in SEL[d].items():
            v = cfg.get("alpha", cfg.get("C", cfg.get("hidden")))
            put(f"sel@{d}@{mo}", None, f"{v:g}" if not isinstance(v, list) else f"{len(v)}$\\times${v[0]}")
f = os.path.join(A_RES, "selected_minilm.json")
if os.path.exists(f):
    for d, cfgs in json.load(open(f)).items():
        SEL.setdefault(d, {})["MiniLM-LR"] = cfgs.get("256orig", {})
        for variant, cfg in cfgs.items():
            put(f"sel@{d}@MiniLM-LR" + ("" if variant == "256orig" else f"@{variant}"), cfg["C"], f"{cfg['C']:g}")
RUNS = {d: pd.read_csv(os.path.join(A_RES, f"runs_{d}.csv")) for d in AN.ALL if os.path.exists(os.path.join(A_RES, f"runs_{d}.csv"))}
for d, r in RUNS.items():
    r["n"] = r["n"].astype(str)
    for n, v in r[(r.experiment == "curve") & (r.model == "LR")].groupby("n").n_features.mean().items():
        put(f"nfeat@{d}@{n}", v, intc(v))
    for n, v in r[(r.experiment == "ablation") & (r.model == "LR")].groupby("n").n_features.mean().items():
        put(f"nfeat2@{d}@{n}", v, intc(v))
    m = r[(r.model == "MLP") & r.experiment.isin(["curve", "curve_mlp_epochs", "curve_mlp_epochs-nostop"])]
    for (exp, n), g in m.groupby(["experiment", "n"]):
        tag = "" if exp == "curve" else f"@x={exp}"
        put(f"mlpupdates@{d}@{n}{tag}", g.updates.mean(), intc(g.updates.mean()))
        put(f"mlpepochs@{d}@{n}{tag}", g.epochs.mean(), num(g.epochs.mean()))
        put(f"mlpbatch@{d}@{n}{tag}", g.batch.iloc[0], str(int(g.batch.iloc[0])))
        put(f"mlpmaxep@{d}@{n}{tag}", g.max_epochs.iloc[0], str(int(g.max_epochs.iloc[0])))

TABLE_KEYS = set()


def T(key, default="--"):
    """The text of a macro for a table cell (recorded, so that the check script covers the tables)."""
    if key in MAC:
        TABLE_KEYS.add(key)
        return MAC[key]
    return default


def V(key):
    return VAL.get(key)


CLAIMS = []


def claim(ok, what):
    """A statement of the article that the results must support; ok = None means that its data are not there yet."""
    CLAIMS.append({"ok": None if ok is None else bool(ok), "claim": what})


def write_all():
    """Write the macros that the text and the tables use; return the names that are used but not defined."""
    used = set(TABLE_KEYS)
    for fn in sorted(os.listdir(A_MS)):
        if fn.endswith(".tex") and not fn.startswith("table_") and fn != "results_macros.tex":
            txt = re.sub(r"(?<!\\)%.*", "", open(os.path.join(A_MS, fn), encoding="utf-8").read())
            used |= set(re.findall(r"\\Ax\{([^}]*)\}", txt))
            for a in re.findall(r"\\AD\{([^}]*)\}", txt):
                used |= {f"d@{a}", f"dlo@{a}", f"dhi@{a}"}
            for a in re.findall(r"\\ACI\{([^}]*)\}", txt):
                used |= {f"lo@{a}", f"hi@{a}"}
            for a in re.findall(r"\\AEst\{([^}]*)\}", txt):
                used |= {f"est@{a}", f"lo@{a}", f"hi@{a}"}
    missing = sorted(k for k in used if k not in MAC)
    head = ["% generated by code/sa_report.py from the result files; do not edit by hand",
            "% a result macro that is not defined stops the compilation instead of printing nothing",
            "\\newcommand{\\Aget}[1]{\\ifcsname #1\\endcsname\\csname #1\\endcsname\\else"
            "\\PackageError{results}{Undefined result macro #1}{Rerun code/sa_report.py}\\fi}",
            "\\newcommand{\\Ax}[1]{\\Aget{#1}}",
            "\\newcommand{\\AD}[1]{\\Aget{d@#1} [\\Aget{dlo@#1}, \\Aget{dhi@#1}]}",
            "\\newcommand{\\ACI}[1]{[\\Aget{lo@#1}, \\Aget{hi@#1}]}",
            "\\newcommand{\\AEst}[1]{\\Aget{est@#1} [\\Aget{lo@#1}, \\Aget{hi@#1}]}"]
    lines = ["\\expandafter\\def\\csname %s\\endcsname{%s}" % (k, MAC[k]) for k in sorted(used) if k in MAC]
    if os.environ.get("SA_DRAFT"):  # a draft compiles with visible placeholders for the macros whose runs are not there yet
        lines += ["\\expandafter\\def\\csname %s\\endcsname{\\textbf{??}}" % k for k in missing]
    open(os.path.join(A_MS, "results_macros.tex"), "w", encoding="utf-8").write("\n".join(head + lines) + "\n")
    json.dump({"text": MAC, "value": VAL}, open(os.path.join(A_RES, "macros_all.json"), "w"))
    print("macros: candidates", len(MAC), "| written", len(lines), "| used but missing", len(missing))
    for k in missing[:80]:
        print("   MISSING", k)
    return missing


if __name__ == "__main__":
    sys.modules["sa_report"] = sys.modules["__main__"]  # code/sa_tables.py imports this module under its file name
    import sa_tables  # noqa: F401  (adds further macros, writes the tables and registers the claims)
    missing = write_all()
    cl = pd.DataFrame(CLAIMS)
    if len(cl):
        cl.to_csv(os.path.join(A_RES, "claims.csv"), index=False)
        bad = cl[cl.ok.isin([False])]
        print("claims:", len(cl), "| not supported:", len(bad), "| not evaluated:", int(cl.ok.isna().sum()))
        for r in bad.itertuples():
            print("   NOT SUPPORTED:", r.claim)
        for r in cl[cl.ok.isna()].itertuples():
            print("   not evaluated:", r.claim)
    sys.exit(1 if missing else 0)
