"""Bootstrap over test documents for the comparisons of Paper A.

    python code/sa_bootstrap.py        (after code/sa_analysis.py)

For every evaluation set the documents are resampled with replacement (10,000 replicates;
one random stream per evaluation set, generator seed 20261212). The same resampled
documents are applied to every seed and to both sides of a comparison on that set, and the
statistic of a cell is the mean over its seeds. Variants of the statistic:
  f1        macro-F1 at the threshold 0.5
  thr       macro-F1 at the validation-selected threshold of each run
  rw        macro-F1 (threshold 0.5) with the documents re-weighted to the class proportions
            of the training data (evaluation sets with other proportions only)
  ls        in-distribution tweet test set re-weighted to the class proportions of the
            official tweet test split (a label shift and nothing else)
  em, oracle (and em_ls, oracle_ls)  macro-F1 of the Platt-scaled scores adjusted to the
            class prior estimated by EM on the whole evaluation set, or to its true class
            proportions; the adjustment is held fixed over the replicates
  auc       area under the ROC curve (learning curves of the tweets, reference runs and
            transfers of every domain)
The intervals describe the sample of test documents with the fitted models held fixed; the
standard deviation over seeds in results/summary.csv describes the training sample (and,
for the MLP, the initialisation). The two review test sets of a short-text control and of
its parent domain hold the same reviews and are resampled together.
Writes
  results/boot_cells.csv      estimate and 95 % interval of every cell
  results/boot_contrasts.csv  estimate, 95 % interval and two-sided bootstrap p-value,
                              p = 2 (b + 1) / (R + 1), of the differences listed below
SA_BOOT_R sets another number of replicates (for a quick test only).
"""
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_A_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import sa_metrics as M  # noqa: E402
import sa_analysis as AN  # noqa: E402

R = int(os.environ.get("SA_BOOT_R", "10000"))
BOOT_SEED = 20261212
CHUNK = 250
A_RES = AN.A_RES
LAB = AN.LAB
t00 = time.time()
PI_TRAIN = {d: float(LAB[f"{d}__ytr"].mean()) for d in AN.ALL}
MODELS = ["NB", "LR", "MLP", "MiniLM-LR", "LR-count"]
SIZES = ["50", "100", "200", "500", "1000", "2000", "5000", "10000", "20000", "full"]
EVALS = {"yelp": ["test"], "amazon": ["test"], "tweets": ["test", "idtest"], "yelp20": ["test"], "amazon20": ["test"]}
REF = "20000"
STRESS_SEEDS = (0, 1, 2)  # the training samples of the train-and-test runs (sa_experiments.STRESS_SEEDS)


def label_key(domain, es):
    """Evaluation sets that hold the same documents are bootstrapped together."""
    base = domain[:-2] if domain.endswith("20") else domain
    m = re.match(r"xdom_([a-z0-9]+)_(test|idtest)$", es)
    if m:
        return (m.group(1), m.group(2))
    m = re.match(r"(stress|full)_(test|idtest)_", es)
    if m:
        return (base, m.group(2)) if m.group(1) == "full" else (base, "stress_" + m.group(2))
    return (base, es)


def group_labels(lk):
    dom, es = lk
    return AN.labels_for(dom, es if not es.startswith("stress_") else f"{es}_clean")


def wants_auc(exp, dom, n, es):
    return exp == "curve" and not es.startswith(("stress_", "full_"))  # every size of the learning curves, and the transfer sets


def wants_prior_variants(exp, n, es):
    return exp == "curve" and n == REF and not es.startswith(("stress_", "full_"))


# ------------------------------------------------------------------ collect the predictions, grouped by label vector
groups = {}  # label key -> {"bin": [(cell, seed, predictions, target prior of the weights or None)], "auc": [(cell, seed, scores)]}
for path in AN.score_files():
    info = AN.parse(path)
    z = np.load(path)
    exp, dom, n = info["experiment"], info["domain"], str(info["n"])
    names = [k for k in z.files if not k.startswith("oov__")]
    for mo in sorted({k.split("__")[0] for k in names}):
        sets = [k.split("__", 1)[1] for k in names if k.startswith(mo + "__")]
        thr = cal = None
        if "val" in sets and mo != "Majority":
            pva = z[f"{mo}__val"].astype(np.float64)
            yva = LAB[f"{dom}__yva"][:len(pva)]
            thr, cal, pi_val = M.best_threshold(yva, pva), M.platt(yva, pva), float(yva.mean())
        for es in sets:
            if es == "val":
                continue
            name, seed = AN.split_pattern(exp, es, info["seed"])
            lk = label_key(dom, name)
            cell = (exp, dom, n, str(info["ngram"]), str(info["level"]), mo, name)
            p = z[f"{mo}__{es}"]
            g = groups.setdefault(lk, {"bin": [], "auc": []})
            y = group_labels(lk)
            pi_eval = float(y.mean())
            shifted = abs(pi_eval - PI_TRAIN[dom]) > 0.02
            ls = dom == "tweets" and name == "idtest"
            g["bin"].append((cell + ("f1",), seed, p >= 0.5, None))
            if shifted:
                g["bin"].append((cell + ("rw",), seed, p >= 0.5, PI_TRAIN[dom]))
            if exp == "curve" and n == REF and name in ("test", "idtest") and dom in AN.MAIN and seed in STRESS_SEEDS:
                # the clean reference of the two stress settings: the three training samples that were also retrained
                c3 = ("curve3",) + cell[1:]
                g["bin"].append((c3 + ("f1",), seed, p >= 0.5, None))
                if shifted:
                    g["bin"].append((c3 + ("rw",), seed, p >= 0.5, PI_TRAIN[dom]))
            if ls:
                g["bin"].append((cell + ("ls",), seed, p >= 0.5, AN.PI_TEST_TWEETS))
            if thr is not None:
                g["bin"].append((cell + ("thr",), seed, p >= thr, None))
                if wants_prior_variants(exp, n, name):
                    pc = cal(p.astype(np.float64))
                    g["bin"].append((cell + ("em",), seed, M.em_prior(pc, pi_val)[1] >= 0.5, None))
                    if shifted:
                        g["bin"].append((cell + ("oracle",), seed, M.adjust_prior(pc, pi_val, pi_eval) >= 0.5, None))
                    if ls:
                        w = M.prior_weights(y, AN.PI_TEST_TWEETS)
                        g["bin"].append((cell + ("em_ls",), seed, M.em_prior(pc, pi_val, w=w)[1] >= 0.5, AN.PI_TEST_TWEETS))
                        g["bin"].append((cell + ("oracle_ls",), seed, M.adjust_prior(pc, pi_val, AN.PI_TEST_TWEETS) >= 0.5, AN.PI_TEST_TWEETS))
            if wants_auc(exp, dom, n, name) and mo != "Majority":
                g["auc"].append((cell + ("auc",), seed, p.astype(np.float32)))
print("collected", len(groups), "evaluation sets,", sum(len(g["bin"]) for g in groups.values()), "columns,",
      sum(len(g["auc"]) for g in groups.values()), "AUC columns", round(time.time() - t00), "s", flush=True)


def f1_weighted(Wt, y, TPm, FPm, w=None):
    """Macro-F1 of every column for every row of resampling weights (optionally with document weights w)."""
    Ww = Wt if w is None else Wt * w[None, :]
    pos, tot = Ww @ y, Ww.sum(axis=1)
    tp, fp = Ww @ TPm, Ww @ FPm
    return M.f1_from_counts(tp, fp, pos[:, None] - tp, (tot - pos)[:, None] - fp)


def _load_c():
    """The weighted AUC in C (code/auc_boot.c), compiled on first use; None if no compiler is available."""
    import ctypes
    import subprocess
    import tempfile
    src = os.path.join(HERE, "auc_boot.c")
    lib = os.path.join(tempfile.gettempdir(), f"auc_boot_{os.getuid()}_{int(os.path.getmtime(src))}.so")
    try:
        if not os.path.exists(lib):
            subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", lib, src], check=True, capture_output=True)
        fn = ctypes.CDLL(lib).auc_boot
        fn.restype = None
        ptr = np.ctypeslib.ndpointer
        fn.argtypes = [ptr(np.float32, flags="C"), ctypes.c_int, ctypes.c_int, ptr(np.int32, flags="C"), ptr(np.int32, flags="C"),
                       ptr(np.uint8, flags="C"), ptr(np.float64, flags="C")]
        return fn
    except Exception as exc:  # the numpy version below gives the same numbers, more slowly
        print("auc_boot.c not compiled (", type(exc).__name__, "): using numpy", flush=True)
        return None


_AUC_C = None if os.environ.get("SA_BOOT_NUMPY") else _load_c()


def auc_prepare(scores, y):
    order = np.argsort(scores, kind="stable").astype(np.int32)
    s = scores[order]
    new = np.r_[True, s[1:] != s[:-1]]
    return order, np.cumsum(new).astype(np.int32), np.ascontiguousarray(y.astype(np.uint8))


def auc_weighted(prep, Wt):
    """AUC of one column of scores for every row of the weight matrix Wt (documents with equal scores count half)."""
    order, gid, ypos = prep
    if _AUC_C is not None:
        out = np.empty(len(Wt), dtype=np.float64)
        _AUC_C(np.ascontiguousarray(Wt, dtype=np.float32), len(Wt), Wt.shape[1], order, gid, ypos, out)
        return out
    Wo = Wt[:, order].astype(np.float64)
    wp = Wo * ypos[order][None, :]
    wn = Wo - wp
    starts = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1]])
    wp, wn = np.add.reduceat(wp, starts, axis=1), np.add.reduceat(wn, starts, axis=1)
    below = np.cumsum(wn, axis=1) - wn
    return (wp * (below + 0.5 * wn)).sum(axis=1) / (wp.sum(axis=1) * wn.sum(axis=1))


cells, reps = [], {}
for gi, (lk, g) in enumerate(sorted(groups.items())):
    t0 = time.time()
    y = group_labels(lk).astype(np.float32)
    n = len(y)
    items = g["bin"]
    P = np.stack([it[2] for it in items], axis=1).astype(np.float32)  # documents x columns
    assert P.shape[0] == n, (lk, P.shape, n)
    TPm, FPm = P * y[:, None], P * (1 - y)[:, None]
    del P
    keys = sorted({it[0] for it in items})
    kidx = {k: i for i, k in enumerate(keys)}
    A = np.zeros((len(items), len(keys)), dtype=np.float32)  # averages the columns of a cell (its seeds)
    for j, it in enumerate(items):
        A[j, kidx[it[0]]] = 1.0
    nseed = A.sum(axis=0)
    A /= nseed[None, :]
    by_w = {}
    for j, it in enumerate(items):
        by_w.setdefault(it[3], []).append(j)
    wvec = {pi: (None if pi is None else M.prior_weights(y, pi).astype(np.float32)) for pi in by_w}
    aprep = [(it[0], auc_prepare(it[2], y)) for it in g["auc"]]
    akeys = sorted({it[0] for it in g["auc"]})
    acount = {k: sum(1 for it in g["auc"] if it[0] == k) for k in akeys}
    out = np.empty((R, len(keys)), dtype=np.float32)
    aout = {k: np.zeros(R, dtype=np.float64) for k in akeys}
    rng = np.random.default_rng([BOOT_SEED, gi])
    for s in range(0, R, CHUNK):
        Wt = rng.multinomial(n, np.full(n, 1.0 / n), size=min(CHUNK, R - s)).astype(np.float32)
        f1 = np.empty((len(Wt), len(items)), dtype=np.float32)
        for pi, cols in by_w.items():
            f1[:, cols] = f1_weighted(Wt, y, TPm[:, cols], FPm[:, cols], wvec[pi])
        out[s:s + len(Wt)] = f1 @ A
        for k, prep in aprep:
            aout[k][s:s + len(Wt)] += auc_weighted(prep, Wt) / acount[k]
    ones = np.ones((1, n), dtype=np.float32)
    f1 = np.empty((1, len(items)), dtype=np.float32)
    for pi, cols in by_w.items():
        f1[:, cols] = f1_weighted(ones, y, TPm[:, cols], FPm[:, cols], wvec[pi])
    est = (f1 @ A)[0]
    for k, i in kidx.items():
        reps[k] = (float(est[i]), out[:, i].copy(), int(nseed[i]))
    for k in akeys:
        e = float(np.mean([auc_weighted(prep, ones)[0] for kk, prep in aprep if kk == k]))
        reps[k] = (e, aout[k].astype(np.float32), acount[k])
    for k in list(keys) + akeys:
        e, r, ns = reps[k]
        lo, hi = np.percentile(r, [2.5, 97.5])
        cells.append(dict(zip(["experiment", "domain", "n", "ngram", "level", "model", "evalset", "variant"], k),
                          estimate=100 * e, lo=100 * lo, hi=100 * hi, seeds=ns, n_docs=n))
    print("bootstrapped", lk, "columns", len(items), "cells", len(keys), "auc cells", len(akeys), round(time.time() - t0), "s", flush=True)
    del TPm, FPm, out
cells = pd.DataFrame(cells)
cells.to_csv(os.path.join(A_RES, "boot_cells.csv"), index=False)


# ------------------------------------------------------------------ contrasts
def cell(exp, dom, n, mo, es, ngram=None, level="none", variant="f1"):
    if ngram is None:
        ngram = "emb" if mo == "MiniLM-LR" else "1"
    return (exp, dom, str(n), str(ngram), str(level), mo, es, variant)


def lkey(c):
    return label_key(c[1], c[6])


rows = []


def contrast(plus, minus, name, family):
    """Sum of the cells in `plus` minus the sum of the cells in `minus` (two cells: a difference; four: a difference of differences)."""
    cs = list(plus) + list(minus)
    if any(c not in reps for c in cs):
        return
    est = sum(reps[c][0] for c in plus) - sum(reps[c][0] for c in minus)
    d = sum(reps[c][1].astype(np.float64) for c in plus) - sum(reps[c][1].astype(np.float64) for c in minus)
    lo, hi = np.percentile(d, [2.5, 97.5])
    side = min((d <= 0).sum(), (d >= 0).sum())
    rows.append({"family": family, "name": name, "plus": " + ".join("|".join(c) for c in plus), "minus": " + ".join("|".join(c) for c in minus),
                 "diff": 100 * est, "lo": 100 * lo, "hi": 100 * hi, "p_boot": min(1.0, 2 * (side + 1) / (len(d) + 1)),
                 "n_sets": len({lkey(c) for c in cs})})


def variants_of(dom, es):
    v = ["f1", "thr", "auc"]
    if (dom, es) == ("tweets", "test"):
        v.append("rw")
    if (dom, es) == ("tweets", "idtest"):
        v.append("ls")
    return v


for dom, evs in EVALS.items():
    for es in evs:
        for n in SIZES:
            for v in variants_of(dom, es):
                c = lambda exp, mo: cell(exp, dom, n, mo, es, variant=v)  # noqa: E731
                for i, a in enumerate(MODELS):  # models against each other on the learning curve
                    for b in MODELS[i + 1:]:
                        contrast([c("curve", a)], [c("curve", b)], f"{a}-{b}@{dom}@{es}@{n}@{v}", "models")
                for a in ("NB", "LR", "MiniLM-LR"):  # controls against the main run
                    contrast([c("curve_retuned", a)], [c("curve", a)], f"retuned-fixed@{a}@{dom}@{es}@{n}@{v}", "retuned")
                for a in ("NB", "LR", "MLP", "MiniLM-LR"):
                    contrast([c("curve_balanced", a)], [c("curve", a)], f"balanced-plain@{a}@{dom}@{es}@{n}@{v}", "balanced")
                for sch in ("epochs", "epochs-nostop"):
                    contrast([c(f"curve_mlp_{sch}", "MLP")], [c("curve", "MLP")], f"mlp_{sch}-updates@{dom}@{es}@{n}@{v}", "schedule")
                contrast([c("curve_mlp_epochs-nostop", "MLP")], [c("curve_mlp_epochs", "MLP")], f"mlp_nostop-stop@{dom}@{es}@{n}@{v}", "schedule")
                for a, b in (("NB", "LR"), ("NB", "MiniLM-LR"), ("LR", "MiniLM-LR")):  # re-tuned or class-weighted models against each other
                    contrast([c("curve_retuned", a)], [c("curve_retuned", b)], f"{a}-{b}@retuned@{dom}@{es}@{n}@{v}", "models-retuned")
                for a, b in (("NB", "LR"), ("NB", "MLP"), ("LR", "MLP"), ("NB", "MiniLM-LR"), ("LR", "MiniLM-LR"), ("MLP", "MiniLM-LR")):
                    contrast([c("curve_balanced", a)], [c("curve_balanced", b)], f"{a}-{b}@balanced@{dom}@{es}@{n}@{v}", "models-balanced")
        for n in ("2000", REF):  # bigram ablation
            for a in ("NB", "LR", "MLP"):
                contrast([cell("ablation", dom, n, a, es, ngram=2)], [cell("curve", dom, n, a, es)], f"bigram-unigram@{a}@{dom}@{es}@{n}", "bigram")
            for a in ("NB", "LR"):
                contrast([cell("ablation_retuned", dom, n, a, es, ngram=2)], [cell("curve_retuned", dom, n, a, es)],
                         f"bigram-unigram@retuned@{a}@{dom}@{es}@{n}", "bigram")
        if dom not in AN.MAIN:
            continue
        # stress on the perturbed full sets: train-and-test against test-only, and both against clean text
        for kind, levels in (("wd", [0.1, 0.2, 0.3, 0.5]), ("rare", [2, 5, 10, 25, 50])):
            for lev in levels:
                for v in (["f1", "rw"] if (dom, es) == ("tweets", "test") else ["f1"]):
                    loss = {}
                    for a in ("NB", "LR", "MLP"):
                        tt = cell(f"{kind}_traintest", dom, REF, a, es, level=lev, variant=v)
                        to = cell("curve", dom, REF, a, f"full_{es}_{kind}_{lev}", variant=v)
                        cl = cell("curve3", dom, REF, a, es, variant=v)  # clean text, the same three training samples
                        loss[a] = (cl, to, tt)
                        contrast([tt], [to], f"tt-to@{a}@{dom}@{es}@{kind}@{lev}@{v}", "settings")
                        contrast([cl], [to], f"clean-to@{a}@{dom}@{es}@{kind}@{lev}@{v}", "settings-loss")
                        contrast([cl], [tt], f"clean-tt@{a}@{dom}@{es}@{kind}@{lev}@{v}", "settings-loss")
                    for a, b in (("NB", "LR"), ("NB", "MLP"), ("LR", "MLP")):  # which model loses more
                        contrast([loss[a][0], loss[b][1]], [loss[a][1], loss[b][0]], f"lossdiff-to@{a}-{b}@{dom}@{es}@{kind}@{lev}@{v}", "settings-models")
                        contrast([loss[a][0], loss[b][2]], [loss[a][2], loss[b][0]], f"lossdiff-tt@{a}-{b}@{dom}@{es}@{kind}@{lev}@{v}", "settings-models")
        # test-only stress on the subsets of 2,000 documents: loss of every model, and the encoder against the others
        pert = [("wd", p) for p in (0.1, 0.2, 0.3, 0.5)] + [("rare", k) for k in (2, 5, 10, 25, 50)]
        extra = [("rareseen", k) for k in (2, 5, 10, 25, 50)] + [("unseen", "")]
        for v in (["f1", "rw"] if (dom, es) == ("tweets", "test") else ["f1"]):
            def sub(a, tag, v=v):
                if a == "MiniLM-LR":
                    return cell("enc_stress", dom, REF, a, f"stress_{es}_{tag}", level="stress", variant=v)
                return cell("curve", dom, REF, a, f"stress_{es}_{tag}", variant=v)
            for kind, lev in pert + extra:
                tag = f"{kind}_{lev}" if lev != "" else kind
                for a in MODELS:
                    contrast([sub(a, "clean")], [sub(a, tag)], f"loss@{a}@{dom}@{es}@{kind}@{lev}@{v}", "stress-loss")
                for b in ("NB", "LR", "MLP"):
                    contrast([sub("MiniLM-LR", "clean"), sub(b, tag)], [sub("MiniLM-LR", tag), sub(b, "clean")],
                             f"lossdiff@MiniLM-LR-{b}@{dom}@{es}@{kind}@{lev}@{v}", "stress-models")
                    contrast([sub("MiniLM-LR", tag)], [sub(b, tag)], f"MiniLM-LR-{b}@{dom}@{es}@{kind}@{lev}@{v}", "stress-level")
                for a, b in (("NB", "LR"), ("NB", "MLP"), ("LR", "MLP")):
                    contrast([sub(a, "clean"), sub(b, tag)], [sub(a, tag), sub(b, "clean")], f"lossdiff@{a}-{b}@{dom}@{es}@{kind}@{lev}@{v}", "stress-models")
# the tweet test split as a shift: document shift at fixed class proportions, label shift on fixed documents, and their effect on the gaps
for n in SIZES:
    T = lambda mo, es, v: cell("curve", "tweets", n, mo, es, variant=v)  # noqa: E731
    for a in MODELS:
        contrast([T(a, "test", "f1")], [T(a, "idtest", "f1")], f"official-id@{a}@{n}", "shift")
        contrast([T(a, "test", "rw")], [T(a, "idtest", "f1")], f"docshift@{a}@{n}", "shift")
        contrast([T(a, "idtest", "ls")], [T(a, "idtest", "f1")], f"labelshift@{a}@{n}", "shift")
        contrast([T(a, "test", "f1")], [T(a, "idtest", "ls")], f"docshift-at-test-prior@{a}@{n}", "shift")
        contrast([T(a, "test", "auc")], [T(a, "idtest", "auc")], f"docshift-auc@{a}@{n}", "shift")
        for v in ("em", "oracle"):
            contrast([T(a, "test", v)], [T(a, "test", "f1")], f"{v}-plain@{a}@test@{n}", "prior-correction")
            contrast([T(a, "idtest", v + "_ls")], [T(a, "idtest", "ls")], f"{v}-plain@{a}@idtest-ls@{n}", "prior-correction")
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            gap = lambda es, v: ([T(a, es, v)], [T(b, es, v)])  # noqa: E731
            for (e1, v1), (e2, v2), tag in ((("test", "f1"), ("idtest", "f1"), "official-id"), (("test", "rw"), ("idtest", "f1"), "docshift"),
                                            (("idtest", "ls"), ("idtest", "f1"), "labelshift"), (("test", "auc"), ("idtest", "auc"), "docshift-auc")):
                p1_, m1_ = gap(e1, v1)
                p2_, m2_ = gap(e2, v2)
                contrast(p1_ + m2_, m1_ + p2_, f"gapchange-{tag}@{a}-{b}@{n}", "shift-gaps")
            for v in ("em", "oracle"):
                contrast([T(a, "test", v)], [T(b, "test", v)], f"{a}-{b}@tweets@test@{n}@{v}", "models-corrected")
                contrast([T(a, "idtest", v + "_ls")], [T(b, "idtest", v + "_ls")], f"{a}-{b}@tweets@idtest@{n}@{v}_ls", "models-corrected")
# short texts without shift: the gap between two models on the reviews cut to 20 tokens against the whole reviews
for dom in ("yelp", "amazon"):
    for n in SIZES:
        for v in ("f1", "thr", "auc"):
            for a in MODELS:
                contrast([cell("curve", dom + "20", n, a, "test", variant=v)], [cell("curve", dom, n, a, "test", variant=v)], f"short-whole@{a}@{dom}@{n}@{v}", "length")
            for i, a in enumerate(MODELS):
                for b in MODELS[i + 1:]:
                    contrast([cell("curve", dom + "20", n, a, "test", variant=v), cell("curve", dom, n, b, "test", variant=v)],
                             [cell("curve", dom + "20", n, b, "test", variant=v), cell("curve", dom, n, a, "test", variant=v)],
                             f"gapchange-short@{a}-{b}@{dom}@{n}@{v}", "length-gaps")
# transfer: the model trained in the target domain against the model trained in the source domain, on the target documents
for src in AN.MAIN:
    for tgt in AN.MAIN:
        if src == tgt:
            continue
        for es in EVALS[tgt]:
            xs = f"xdom_{tgt}_{es}"
            for v in ("f1", "auc", "rw", "thr", "em", "oracle"):
                for a in MODELS:
                    contrast([cell("curve", tgt, REF, a, es, variant="f1" if v in ("rw", "em", "oracle") else v)],
                             [cell("curve", src, REF, a, xs, variant=v)], f"indomain-transfer@{a}@{src}>{tgt}@{es}@{v}", "transfer")
                for i, a in enumerate(MODELS):
                    for b in MODELS[i + 1:]:
                        contrast([cell("curve", src, REF, a, xs, variant=v)], [cell("curve", src, REF, b, xs, variant=v)],
                                 f"{a}-{b}@{src}>{tgt}@{es}@{v}", "transfer-models")
            for a in MODELS:
                for v in ("em", "oracle", "thr", "rw"):
                    contrast([cell("curve", src, REF, a, xs, variant=v)], [cell("curve", src, REF, a, xs, variant="f1")],
                             f"{v}-plain@{a}@{src}>{tgt}@{es}", "transfer-correction")
# encoder input
for dom in AN.MAIN:
    for es in EVALS[dom]:
        for a, b in (("256joined", "128joined"), ("256orig", "256joined"), ("256orig", "128joined")):
            contrast([cell("enc_ablation", dom, REF, "MiniLM-LR", es, level=a)], [cell("enc_ablation", dom, REF, "MiniLM-LR", es, level=b)],
                     f"enc@{a}-{b}@{dom}@{es}", "encoder")
bc = pd.DataFrame(rows)
bc.to_csv(os.path.join(A_RES, "boot_contrasts.csv"), index=False)
print("cells:", len(cells), "| contrasts:", len(bc), "| replicates:", R, "|", round(time.time() - t00), "s")
