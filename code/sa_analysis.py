"""Metrics of every run of Paper A, computed from the saved scores.

    python code/sa_analysis.py

Reads the scores P(y = 1) written by code/run_bow.py and code/run_minilm.py
($CS_WORKDIR/.cache/paperA/scores, or predictions/scores in the package) and the labels
saved by code/prep_domains.py (labels.npz), and writes results/metrics.csv with one row
per experiment, domain, size, seed, feature set, level, model and evaluation set:
  macro-F1, accuracy, AUC, top-label and positive-class calibration error, Brier score and
  the share of documents predicted positive, all at the threshold 0.5 (columns macro_f1,
  accuracy, auc, ece, ece_pos, brier, pred_pos);
  *_rw   for evaluation sets whose class proportions differ from those of the training
         data: the same metrics with the documents re-weighted to the training proportions;
  *_ls   for the in-distribution tweet test set: the documents re-weighted to the class
         proportions of the official tweet test split (a label shift and nothing else);
  where the run has validation scores:
  macro_f1_thr     macro-F1 at the threshold that maximises validation macro-F1;
  *_platt          after Platt scaling fitted on the validation scores;
  prior_em, *_em   class prior of the evaluation documents estimated by the EM procedure of
                   Saerens et al. from the Platt-scaled scores, and the metrics of the scores
                   adjusted to that prior (uses no labels of the evaluation documents);
  *_oracle         the Platt-scaled scores adjusted to the true class proportions of the
                   evaluation documents (uses their labels: an upper reference);
  the same two corrections under the label-shift re-weighting (*_em_ls, *_oracle_ls).
results/summary.csv holds the mean, standard deviation and number of seeds of every metric.
The encoder's word-dropout stress sets come in five patterns; a pattern is entered as the
seed of its row.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_A_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import sa_metrics as M  # noqa: E402

A_RES = os.path.join(ROOT, "results")
_local = os.path.join(ROOT, "predictions")
A_CACHE = _local if os.path.isdir(os.path.join(_local, "scores")) else os.path.join(os.environ.get("CS_WORKDIR", ""), ".cache", "paperA")
SCORES = os.path.join(A_CACHE, "scores")
MAIN = ["yelp", "amazon", "tweets"]
ALL = ["yelp", "amazon", "tweets", "yelp20", "amazon20"]
KEYS = ["experiment", "domain", "n", "seed", "ngram", "level", "model", "evalset"]


def load_labels():
    """Labels and index sets of every domain (written by prep_domains.py as enc_<domain>.pkl; the package ships labels.npz)."""
    f = os.path.join(A_CACHE, "labels.npz")
    if os.path.exists(f):
        z = np.load(f)
        return {k: z[k] for k in z.files}
    import pickle
    out = {}
    for d in ALL:
        P = pickle.load(open(os.path.join(A_CACHE, f"enc_{d}.pkl"), "rb"))
        out[f"{d}__ytr"] = P["ytr"]
        out[f"{d}__yva"] = P["yva"]
        for e, y in P["labels"].items():
            out[f"{d}__y__{e}"] = y
        for e, idx in P["stress"].items():
            out[f"{d}__stress__{e}"] = idx
        out[f"{d}__fixed_idx"] = P["fixed_idx"]
    np.savez_compressed(f, **out)
    return out


LAB = load_labels()
PI_TEST_TWEETS = float(LAB["tweets__y__test"].mean())


def labels_for(domain, es):
    """True labels of the evaluation set `es` of a run of `domain`."""
    if es in ("test", "idtest"):
        return LAB[f"{domain}__y__{es}"]
    m = re.match(r"xdom_([a-z0-9]+)_(test|idtest)$", es)
    if m:
        return LAB[f"{m.group(1)}__y__{m.group(2)}"]
    m = re.match(r"stress_(test|idtest)_", es)
    if m:
        e = m.group(1)
        return LAB[f"{domain}__y__{e}"][LAB[f"{domain}__stress__{e}"]]
    m = re.match(r"full_(test|idtest)_", es)
    if m:
        return LAB[f"{domain}__y__{m.group(1)}"]
    raise KeyError(es)


def parse(path):
    exp = os.path.basename(os.path.dirname(path))
    m = re.match(r"(?P<domain>[a-z0-9]+)__n(?P<n>\w+)__s(?P<seed>\d+)__g(?P<ngram>\w+)__(?P<level>.+)\.npz$", os.path.basename(path))
    d = m.groupdict()
    return dict(d, experiment=exp, seed=int(d["seed"]))


def split_pattern(experiment, es, seed):
    """The encoder's dropout stress sets are named <set>_s<pattern>: return (set, pattern as the seed)."""
    if experiment == "enc_stress":
        m = re.match(r"(.+)_s(\d+)$", es)
        if m:
            return m.group(1), int(m.group(2))
    return es, seed


def score_files():
    return sorted(os.path.join(dp, f) for dp, _, fs in os.walk(SCORES) for f in fs if f.endswith(".npz"))


def _weighted(y, p1, w, tag):
    return {f"macro_f1_{tag}": M.macro_f1(y, p1, w=w), f"accuracy_{tag}": M.accuracy(y, p1, w=w),
            f"pred_pos_{tag}": float(np.average(np.asarray(p1) >= 0.5, weights=w))}


def compute():
    rows = []
    files = score_files()
    for path in files:
        info = parse(path)
        z = np.load(path)
        dom = info["domain"]
        pi_train = float(LAB[f"{dom}__ytr"].mean())
        keys = [k for k in z.files if not k.startswith("oov__")]
        models = sorted({k.split("__")[0] for k in keys})
        for mo in models:
            sets = [k.split("__", 1)[1] for k in keys if k.startswith(mo + "__")]
            pva = z[f"{mo}__val"].astype(np.float64) if "val" in sets else None
            yva = LAB[f"{dom}__yva"][:len(pva)] if pva is not None else None
            thr = cal = None
            if pva is not None and mo != "Majority":
                thr = M.best_threshold(yva, pva)
                cal = M.platt(yva, pva)
                pi_val = float(yva.mean())
            for es in sets:
                p1 = z[f"{mo}__{es}"].astype(np.float64)
                name, seed = split_pattern(info["experiment"], es, info["seed"])
                y = yva if es == "val" else labels_for(dom, name)
                assert len(y) == len(p1), (path, mo, es, len(y), len(p1))
                r = dict(info, seed=seed, model=mo, evalset=name, **M.all_metrics(y, p1))
                r["oov_rate"] = float(z[f"oov__{es}"]) if f"oov__{es}" in z.files else np.nan
                pi_eval = r["pos_rate"]
                shifted = abs(pi_eval - pi_train) > 0.02 and 0 < pi_eval < 1  # another class prior than the training data
                w_rw = M.prior_weights(y, pi_train) if shifted else None
                w_ls = M.prior_weights(y, PI_TEST_TWEETS) if (dom == "tweets" and name == "idtest") else None
                if shifted:
                    r.update(_weighted(y, p1, w_rw, "rw"))
                if w_ls is not None:
                    r.update(_weighted(y, p1, w_ls, "ls"))
                if thr is not None and es != "val":
                    r["thr"] = thr
                    r["macro_f1_thr"] = M.macro_f1(y, p1, thr)
                    r["pred_pos_thr"] = float((p1 >= thr).mean())
                    pc = cal(p1)
                    r["macro_f1_platt"] = M.macro_f1(y, pc)
                    r["ece_platt"], r["ece_pos_platt"], r["brier_platt"] = M.ece_top(y, pc), M.ece_pos(y, pc), M.brier(y, pc)
                    pi_em, pe = M.em_prior(pc, pi_val)
                    r["prior_em"], r["macro_f1_em"], r["ece_pos_em"] = pi_em, M.macro_f1(y, pe), M.ece_pos(y, pe)
                    r["pred_pos_em"] = float((pe >= 0.5).mean())
                    if shifted:
                        po = M.adjust_prior(pc, pi_val, pi_eval)
                        r["macro_f1_oracle"], r["ece_pos_oracle"] = M.macro_f1(y, po), M.ece_pos(y, po)
                        r["pred_pos_oracle"] = float((po >= 0.5).mean())
                    if w_ls is not None:
                        pi_em, pe = M.em_prior(pc, pi_val, w=w_ls)
                        r["prior_em_ls"], r["macro_f1_em_ls"] = pi_em, M.macro_f1(y, pe, w=w_ls)
                        r["macro_f1_oracle_ls"] = M.macro_f1(y, M.adjust_prior(pc, pi_val, PI_TEST_TWEETS), w=w_ls)
                rows.append(r)
    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(A_RES, "metrics.csv"), index=False)
    num = [c for c in met.columns if c not in KEYS]
    summ = met.groupby([k for k in KEYS if k != "seed"])[num].agg(["mean", "std", "count"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(os.path.join(A_RES, "summary.csv"), index=False)
    print("score files:", len(files), "| metric rows:", len(met), "| experiments:", sorted(met.experiment.unique()), flush=True)
    return met


def load_metrics():
    return pd.read_csv(os.path.join(A_RES, "metrics.csv"), dtype={"n": str, "ngram": str, "level": str})


def load_summary():
    return pd.read_csv(os.path.join(A_RES, "summary.csv"), dtype={"n": str, "ngram": str, "level": str})


if __name__ == "__main__":
    compute()
