"""Independent recomputation for Paper A, second version of the protocol (run by check_numbers.py; uses its
macros, res, check and fail).

Shares no code with code/sa_*.py. Reads only the saved scores P(y = 1) of every run and the labels
(predictions/scores and predictions/labels.npz in the package, or $CS_WORKDIR/.cache/paperA during authoring),
recomputes the metrics with its own functions and compares them with the result macros of the article:
  (a) learning curves and cross-domain sets: macro-F1, accuracy, AUC and the predicted positive share at the
      threshold 0.5, means over training samples;
  (b) the point estimates of the encoder-minus-LR contrasts by size (Table of the encoder);
  (c) the document shift of the tweets: macro-F1 of the official split re-weighted to the class proportion of
      the pool, minus macro-F1 on Tweets-ID;
  (d) the test-only stress on the subsets of 2,000 documents: loss of macro-F1 of every model, the encoder
      included (five dropout patterns), and the encoder-minus-LR difference of the losses;
  (e) the two stress settings on the perturbed full test sets: losses of the test-only and of the retrained runs;
  (f) the inputs of the encoder (ablation).
Bootstrap intervals are not recomputed; their point estimates are.
"""
import glob as _glob
import numpy as np

_root = os.path.dirname(res)
_pred = os.path.join(_root, "predictions")
if os.path.isdir(os.path.join(_pred, "scores")):
    _cache = _pred
else:
    _cache = os.path.join(os.environ.get("CS_WORKDIR", ""), ".cache", "paperA")
_scores = os.path.join(_cache, "scores")
_lab = np.load(os.path.join(_cache, "labels.npz"))


def _f1(y, p, w=None):
    y = np.asarray(y).astype(int)
    pr = (np.asarray(p, dtype=np.float64) >= 0.5).astype(int)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    tp = w[(y == 1) & (pr == 1)].sum()
    fp = w[(y == 0) & (pr == 1)].sum()
    fn = w[(y == 1) & (pr == 0)].sum()
    tn = w[(y == 0) & (pr == 0)].sum()
    f_pos = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else 0.0
    f_neg = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn > 0 else 0.0
    return 100 * (f_pos + f_neg) / 2


def _acc(y, p):
    return 100 * float(((np.asarray(p) >= 0.5).astype(int) == np.asarray(y)).mean())


def _auc(y, p):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    if y.min() == y.max():
        return np.nan
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sp = p[order]
    i = 0
    while i < len(p):  # average ranks for ties
        j = i
        while j + 1 < len(p) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = y.sum()
    n0 = len(y) - n1
    return 100 * (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _labels(dom, es):
    """Labels of an evaluation set of a model trained on dom."""
    if es.startswith("xdom_"):
        tgt, split = es[len("xdom_"):].rsplit("_", 1)
        return _lab[f"{tgt}__y__{split}"]
    if es.startswith("stress_"):  # the subset of 2,000 documents: stress__<set> holds their positions in the test set
        ev = es.split("_")[1]
        return _lab[f"{dom}__y__{ev}"][_lab[f"{dom}__stress__{ev}"]]
    if es.startswith("full_"):
        return _lab[f"{dom}__y__{es.split('_')[1]}"]
    return _lab[f"{dom}__y__{es}"]


def _runs(exp):
    """{(domain, n, seed, group, level): npz} of one experiment."""
    out = {}
    for f in sorted(_glob.glob(os.path.join(_scores, exp, "*.npz"))):
        dom, n, s, g, lev = os.path.basename(f)[:-4].split("__")
        out[(dom, n[1:], int(s[1:]), g[1:], lev)] = np.load(f)
    return out


_curve = _runs("curve")
if not _curve:
    fail("Paper A: no saved scores found (predictions/scores or $CS_WORKDIR/.cache/paperA/scores)")
else:
    # (a) learning curves and cross-domain sets
    cells = {}
    for (dom, n, s, g, lev), z in _curve.items():
        for key in z.files:
            mo, es = key.split("__", 1)
            if mo == "oov" or es == "val" or es.startswith(("stress_", "full_")):
                continue
            y, p = _labels(dom, es), z[key]
            cells.setdefault((dom, n, mo, es), []).append((_f1(y, p), _acc(y, p), _auc(y, p), 100 * float((p >= 0.5).mean())))
    F1 = {}
    for (dom, n, mo, es), v in cells.items():
        v = np.array(v)
        F1[(dom, n, mo, es)] = v[:, 0].mean()
        for j, met in enumerate(("f1", "acc", "auc", "pp")):
            if met == "auc" and mo == "Majority":
                continue
            check(f"{met}@{dom}@{n}@{mo}@{es}", float(np.nanmean(v[:, j])))
    # (b) encoder minus LR by size
    for (dom, n, mo, es), v in F1.items():
        if mo == "MiniLM-LR" and (dom, n, "LR", es) in F1:
            check(f"d@-LR-MiniLM-LR@{dom}@{es}@{n}@f1", v - F1[(dom, n, "LR", es)])
            if (dom, n, "NB", es) in F1:
                check(f"d@-NB-MiniLM-LR@{dom}@{es}@{n}@f1", v - F1[(dom, n, "NB", es)])
    # (c) the document shift of the tweets
    pi_pool = float(_lab["tweets__ytr"].mean())
    ytest = _lab["tweets__y__test"]
    pi_t = ytest.mean()
    w_rw = np.where(ytest == 1, pi_pool / pi_t, (1 - pi_pool) / (1 - pi_t))
    rw = {}
    for (dom, n, s, g, lev), z in _curve.items():
        if dom != "tweets":
            continue
        for key in z.files:
            mo, es = key.split("__", 1)
            if es == "test" and mo != "oov":
                rw.setdefault((n, mo), []).append(_f1(ytest, z[key], w_rw))
    for (n, mo), v in rw.items():
        check(f"f1rw@tweets@{n}@{mo}@test", float(np.mean(v)))
        if ("tweets", n, mo, "idtest") in F1 and mo != "Majority":
            check(f"d@docshift@{mo}@{n}", float(np.mean(v)) - F1[("tweets", n, mo, "idtest")])
    # (d) test-only stress on the subsets: five training samples for the bag-of-words models; for the encoder one
    #     training set, and for word dropout the mean over five dropout patterns
    loss = {}
    for (dom, n, s, g, lev), z in _curve.items():
        if n != "20000" or g != "1":
            continue
        for key in z.files:
            mo, es = key.split("__", 1)
            if mo in ("oov", "Majority") or not es.startswith("stress_") or es.endswith("_clean"):
                continue
            ev = es.split("_")[1]
            clean = z[f"{mo}__stress_{ev}_clean"]
            y = _labels(dom, es)
            kind, lv = es.split("_")[2:4]
            loss.setdefault((mo, dom, ev, kind, lv), []).append(_f1(y, clean) - _f1(y, z[key]))
    for f in sorted(_glob.glob(os.path.join(_scores, "enc_stress", "*.npz"))):
        dom = os.path.basename(f).split("__")[0]
        z = np.load(f)
        for ev in ("test", "idtest"):
            ck = f"MiniLM-LR__stress_{ev}_clean"
            if ck not in z.files:
                continue
            y = _labels(dom, f"stress_{ev}_clean")
            base = _f1(y, z[ck])
            groups = {}
            for key in z.files:
                tag = key.split("__", 1)[1]
                if not tag.startswith(f"stress_{ev}_") or tag.endswith("_clean"):
                    continue
                parts = tag[len(f"stress_{ev}_"):].split("_")
                kind, lv = parts[0], (parts[1] if len(parts) > 1 else "")
                groups.setdefault((kind, lv), []).append(base - _f1(y, z[key]))
            for (kind, lv), v in groups.items():
                loss[("MiniLM-LR", dom, ev, kind, lv)] = v
    L = {k: float(np.mean(v)) for k, v in loss.items()}
    for (mo, dom, ev, kind, lv), v in L.items():
        check(f"d@loss@{mo}@{dom}@{ev}@{kind}@{lv}@f1", v)
        if mo == "MiniLM-LR" and ("LR", dom, ev, kind, lv) in L:
            check(f"d@lossdiff@MiniLM-LR-LR@{dom}@{ev}@{kind}@{lv}@f1", v - L[("LR", dom, ev, kind, lv)])
    # (e) the two stress settings on the perturbed full test sets (seeds of the retrained runs)
    for kind in ("wd", "rare"):
        tt = _runs(f"{kind}_traintest")
        seeds = sorted({k[2] for k in tt})
        acc_ = {}
        for (dom, n, s, g, lv), z in tt.items():
            cz = _curve[(dom, n, s, g, "none")]
            for key in z.files:
                mo, es = key.split("__", 1)
                if mo == "oov" or es == "val":
                    continue
                y = _labels(dom, es)
                c_ = _f1(y, cz[f"{mo}__{es}"])
                to_ = _f1(y, cz[f"{mo}__full_{es}_{kind}_{lv}"])
                acc_.setdefault((mo, dom, es, lv), []).append((c_ - to_, c_ - _f1(y, z[key])))
        for (mo, dom, es, lv), v in acc_.items():
            v = np.array(v)
            check(f"d@clean-to@{mo}@{dom}@{es}@{kind}@{lv}@f1", float(v[:, 0].mean()))
            check(f"d@clean-tt@{mo}@{dom}@{es}@{kind}@{lv}@f1", float(v[:, 1].mean()))
            check(f"d@tt-to@{mo}@{dom}@{es}@{kind}@{lv}@f1", float((v[:, 0] - v[:, 1]).mean()))
    # (f) inputs of the encoder
    for (dom, n, s, g, lev), z in _runs("enc_ablation").items():
        for key in z.files:
            mo, es = key.split("__", 1)
            if es in ("test", "idtest", "val"):
                check(f"f1@{dom}@{n}@{mo}@{es}@x=enc_ablation@l={lev}", _f1(_labels(dom, es) if es != "val" else _lab[f"{dom}__yva"][:len(z[key])], z[key]))
