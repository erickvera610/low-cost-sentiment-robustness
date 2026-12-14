"""Supplementary analyses of Paper A (run after code/sa_analysis.py).

    python code/sa_extra.py

  results/deletion_summary.csv      share of tokens and of in-vocabulary tokens that every perturbation deletes,
                                    and the documents it leaves empty (bag-of-words runs and encoder stress sets)
  results/truncation.csv            word pieces per document and what an input limit of 128 or 256 cuts off
  results/errors_by_wordpieces.csv  error rate by length in word pieces (encoder variants and LR)
  results/error_strata.csv          error rate of documents with and without a negation or contrast cue within
                                    quartiles of document length, with bootstrap intervals
  results/error_adjusted.csv        difference of the error rates with and without a cue: crude, adjusted for
                                    length, and adjusted for length and true class (direct standardisation)
  results/reliability.csv           reliability curves of the positive-class probability (raw and Platt-scaled)
  results/cost.csv                  CPU time of feature extraction, encoding, fitting and prediction
  results/shift_diagnostics.csv     how well a classifier separates the tweet training pool from each tweet test
                                    set (cross-validated AUC, all documents and within each class)
  results/shift_tokens.csv          the words whose document frequency differs most between the tweet pool and
                                    the official tweet test split
Per-document features (number of tokens, of word pieces, cue flags) are read from doc_features.npz; the file is
built from the texts when it is missing (this needs code/prep_domains.py and the encoder stage to have run) and
is shipped with the saved scores, so that the analyses can be repeated without the texts. The domain classifier
of the shift diagnostics needs the texts and is skipped when they are not available.
Error rates are means over the five training samples of the reference setting; their intervals are percentile
bootstrap intervals over test documents (2,000 replicates, generator seed 20261212).
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_A_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import sa_metrics as M  # noqa: E402
import sa_analysis as AN  # noqa: E402

A_RES, A_CACHE, LAB = AN.A_RES, AN.A_CACHE, AN.LAB
EMB = os.path.join(A_CACHE, "emb2")
NEG = {"not", "no", "never", "nothing", "nobody", "none", "neither", "nor", "without", "cannot"}
CONTRAST = {"but", "however", "although", "though", "yet", "whereas", "nevertheless"}
# n't clitics whose apostrophe the tokeniser drops: written as the literal escape \u2019 in the TweetEval training split
# ("don u2019t") or with a typographic apostrophe in its official test split ("don t"); round 3 of the review
NT_STEMS = {"don", "can", "won", "isn", "doesn", "didn", "wasn", "aren", "couldn", "shouldn", "wouldn", "haven", "hasn", "hadn",
            "weren", "ain", "needn", "mustn", "mightn", "shan"}


def has_negation(t):
    """A negation cue: one of NEG, a token ending in n't, or an n't clitic split off by an escaped or typographic apostrophe."""
    for i, w in enumerate(t):
        if w in NEG or w.endswith("n't"):
            return True
        if (w == "u2019t" or w == "t") and i > 0 and t[i - 1] in NT_STEMS:
            return True
    return False
MODELS = ["NB", "LR", "MLP", "MiniLM-LR"]
EVALS = {"yelp": ["test"], "amazon": ["test"], "tweets": ["test", "idtest"]}
REF = "20000"
B, BOOT_SEED = 2000, 20261212
met = AN.load_metrics()


# ------------------------------------------------------------------ per-document features
def doc_features():
    f = os.path.join(A_CACHE, "doc_features.npz")
    if os.path.exists(f):
        z = np.load(f)
        return {k: z[k] for k in z.files}
    out = {}
    for d in AN.ALL:
        if d in AN.MAIN:
            ev = pickle.load(open(os.path.join(A_CACHE, f"evaltok_{d}.pkl"), "rb"))
            for e, (tok, _) in ev.items():
                out[f"{d}__{e}__ntok"] = np.array([len(t) for t in tok], dtype=np.int32)
                out[f"{d}__{e}__neg"] = np.array([has_negation(t) for t in tok])
                out[f"{d}__{e}__contrast"] = np.array([any(w in CONTRAST for w in t) for t in tok])
        for name in os.listdir(EMB):
            if name.startswith(f"{d}__wp__"):
                _, _, form, part = name[:-4].split("__")
                out[f"{d}__{part}__wp_{form}"] = np.load(os.path.join(EMB, name))
    np.savez_compressed(f, **out)
    return out


F = doc_features()


# ------------------------------------------------------------------ deletion shares (R5)
def deletion_summary():
    rows = []
    for d in AN.MAIN:
        f = os.path.join(A_RES, f"deletion_{d}.csv")
        if os.path.exists(f):
            rows.append(pd.read_csv(f).assign(model_family="bag-of-words"))
    f = os.path.join(A_RES, "deletion_encoder.csv")
    if os.path.exists(f):
        e = pd.read_csv(f)
        pk = e.perturbation.str.extract(r"^(wd|rareseen|rare|unseen)_?([0-9.]*)(?:_s(\d))?$")
        e["kind"], e["level"], e["seed"] = pk[0], pd.to_numeric(pk[1], errors="coerce").fillna(0), pd.to_numeric(pk[2], errors="coerce").fillna(0).astype(int)
        rows.append(e.assign(setting="test-only", model_family="encoder"))
    if not rows:
        return
    df = pd.concat(rows, ignore_index=True)
    df["deleted"] = 1 - df.tokens_after / df.tokens_before
    df["deleted_invocab"] = 1 - df.invocab_after / df.invocab_before
    df["deleted_unseen_points"] = ((df.tokens_before - df.tokens_after) - (df.invocab_before - df.invocab_after)) / df.tokens_before
    df["unseen_before"] = 1 - df.invocab_before / df.tokens_before
    df["empty_after_share"] = df.empty_after / df.n_docs
    g = df.groupby(["model_family", "domain", "setting", "part", "kind", "level"])
    out = g.agg(seeds=("seed", "nunique"), n_docs=("n_docs", "first"), deleted=("deleted", "mean"), deleted_invocab=("deleted_invocab", "mean"),
                deleted_unseen_points=("deleted_unseen_points", "mean"), unseen_before=("unseen_before", "mean"),
                empty_before=("empty_before", "mean"), empty_after=("empty_after", "mean"), empty_after_share=("empty_after_share", "mean")).reset_index()
    out.to_csv(os.path.join(A_RES, "deletion_summary.csv"), index=False)
    print("deletion_summary.csv", len(out), "rows")


# ------------------------------------------------------------------ truncation (R4)
def truncation():
    rows = []
    for key, wp in F.items():
        d, part, feat = key.split("__")
        if not feat.startswith("wp_"):
            continue
        r = {"domain": d, "part": part, "form": feat[3:], "n_docs": len(wp), "mean_wp": float(wp.mean()), "median_wp": float(np.median(wp)),
             "max_wp": int(wp.max())}
        for limit in (128, 256):
            room = limit - 2  # the two special tokens count towards the limit
            r[f"docs_cut_{limit}"] = float((wp > room).mean())
            r[f"wp_cut_{limit}"] = float(np.clip(wp - room, 0, None).sum() / wp.sum())
        rows.append(r)
    pd.DataFrame(rows).sort_values(["domain", "form", "part"]).to_csv(os.path.join(A_RES, "truncation.csv"), index=False)
    print("truncation.csv", len(rows), "rows")


# ------------------------------------------------------------------ helpers for the error analyses
def ref_errors(d, e, mo, exp="curve", level="none"):
    """Per-document error of the reference runs of a model, averaged over its seeds (None if there are no runs)."""
    y = LAB[f"{d}__y__{e}"]
    errs = []
    for seed in range(5):
        ng = "emb" if mo == "MiniLM-LR" else "1"
        f = os.path.join(AN.SCORES, exp, f"{d}__n{REF}__s{seed}__g{ng}__{level}.npz")
        if os.path.exists(f):
            z = np.load(f)
            if f"{mo}__{e}" in z.files:
                errs.append(((z[f"{mo}__{e}"] >= 0.5).astype(int) != y).astype(np.float32))
    return (np.mean(errs, axis=0), len(errs)) if errs else (None, 0)


def boot_weights(n, rng):
    for s in range(0, B, 250):
        yield rng.multinomial(n, np.full(n, 1.0 / n), size=min(250, B - s)).astype(np.float32)


def rate_ci(err, mask, W):
    """Error rate of the documents in `mask` and its bootstrap interval; W: list of weight matrices."""
    m = mask.astype(np.float32)
    if m.sum() == 0:
        return np.nan, np.nan, np.nan, None
    reps = np.concatenate([(w @ (m * err)) / np.maximum(w @ m, 1e-9) for w in W])
    return float(err[mask].mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)), reps


# ------------------------------------------------------------------ errors by length in word pieces (R4)
def errors_by_wordpieces():
    rows = []
    for d, evs in EVALS.items():
        for e in evs:
            k = f"{d}__{e}__wp_orig"
            if k not in F:
                continue
            wp = F[k]
            strata = {"up to 126": wp <= 126, "127 to 254": (wp > 126) & (wp <= 254), "over 254": wp > 254}
            rng = np.random.default_rng([BOOT_SEED, 1, len(rows)])
            W = list(boot_weights(len(wp), rng))
            runs = [("MiniLM-LR", "curve", "none", "256orig, five training samples"), ("LR", "curve", "none", "five training samples"),
                    ("NB", "curve", "none", "five training samples"), ("MLP", "curve", "none", "five training samples")]
            runs += [("MiniLM-LR", "enc_ablation", v, f"{v}, fixed training set") for v in ("256orig", "256joined", "128joined")]
            for mo, exp, level, note in runs:
                err, ns = ref_errors(d, e, mo, exp, level)
                if err is None:
                    continue
                for sname, mask in strata.items():
                    est, lo, hi, _ = rate_ci(err, mask, W)
                    rows.append({"domain": d, "evalset": e, "model": mo, "experiment": exp, "variant": level, "note": note, "seeds": ns,
                                 "stratum": sname, "n_docs": int(mask.sum()), "share_docs": float(mask.mean()),
                                 "error": est, "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(os.path.join(A_RES, "errors_by_wordpieces.csv"), index=False)
    print("errors_by_wordpieces.csv", len(rows), "rows")


# ------------------------------------------------------------------ negation and contrast within strata of length and class
def error_strata():
    """Error rate of documents with and without a cue.

    Documents with a negation or contrast cue are longer than the others and, in the tweets, more often negative,
    and the error rate depends on both. The crude difference of the error rates is therefore also given after
    direct standardisation over (a) the quartiles of document length and (b) the quartiles of length crossed
    with the true class: the difference is computed within every stratum and averaged with the shares of the
    strata as weights. Strata with fewer than 30 documents on either side are left out (their weight is reported).
    """
    srows, arows = [], []
    for d, evs in EVALS.items():
        for e in evs:
            if f"{d}__{e}__ntok" not in F:
                continue
            ntok = F[f"{d}__{e}__ntok"]
            y = LAB[f"{d}__y__{e}"]
            qs = np.quantile(ntok, [0.25, 0.5, 0.75])
            quart = np.searchsorted(qs, ntok, side="left")  # 0..3, ties go to the lower quartile
            rng = np.random.default_rng([BOOT_SEED, 2, len(srows)])
            W = list(boot_weights(len(ntok), rng))
            errs = {mo: ref_errors(d, e, mo)[0] for mo in MODELS}
            errs = {mo: v for mo, v in errs.items() if v is not None}
            schemes = {"length": [(quart == q) for q in range(4)],
                       "length+class": [(quart == q) & (y == c) for q in range(4) for c in (0, 1)]}
            for cue in ("neg", "contrast"):
                has = F[f"{d}__{e}__{cue}"].astype(bool)
                adj = {}
                for mo, err in errs.items():
                    c1, l1, h1, r1 = rate_ci(err, has, W)
                    c0, l0, h0, r0 = rate_ci(err, ~has, W)
                    row = {"domain": d, "evalset": e, "cue": cue, "model": mo, "share_with": float(has.mean()),
                           "share_negative_with": float((y[has] == 0).mean()), "share_negative_without": float((y[~has] == 0).mean()),
                           "median_tokens_with": float(np.median(ntok[has])), "median_tokens_without": float(np.median(ntok[~has])),
                           "err_with": c1, "err_without": c0, "crude_diff": c1 - c0,
                           "crude_lo": float(np.percentile(r1 - r0, 2.5)), "crude_hi": float(np.percentile(r1 - r0, 97.5)), "versus": ""}
                    for sname, strata in schemes.items():
                        num, den, est = np.zeros(B), 0.0, 0.0
                        for k, st in enumerate(strata):
                            a, b_ = has & st, ~has & st
                            ea, la, ha, ra = rate_ci(err, a, W)
                            eb, lb, hb, rb = rate_ci(err, b_, W)
                            if sname == "length":
                                srows.append({"domain": d, "evalset": e, "cue": cue, "model": mo, "quartile": k + 1,
                                              "tokens_from": int(ntok[st].min()), "tokens_to": int(ntok[st].max()),
                                              "n_with": int(a.sum()), "n_without": int(b_.sum()), "share_with": float(a.sum() / max(st.sum(), 1)),
                                              "err_with": ea, "err_with_lo": la, "err_with_hi": ha,
                                              "err_without": eb, "err_without_lo": lb, "err_without_hi": hb})
                            if min(a.sum(), b_.sum()) >= 30:
                                wq = float(st.mean())
                                num += wq * (ra - rb)
                                est += wq * (ea - eb)
                                den += wq
                        tag = "adjusted" if sname == "length" else "adjusted2"
                        if den > 0:
                            adj[(mo, tag)] = (est / den, num / den)
                            row.update({f"{tag}_diff": est / den, f"{tag}_lo": float(np.percentile(num / den, 2.5)),
                                        f"{tag}_hi": float(np.percentile(num / den, 97.5)), f"{tag}_weight": den})
                    arows.append(row)
                for mo in errs:  # is the adjusted effect of the cue larger for one model than for logistic regression?
                    if mo == "LR":
                        continue
                    row = {"domain": d, "evalset": e, "cue": cue, "model": mo, "versus": "LR"}
                    for tag in ("adjusted", "adjusted2"):
                        if (mo, tag) in adj and ("LR", tag) in adj:
                            dd = adj[(mo, tag)][1] - adj[("LR", tag)][1]
                            row.update({f"{tag}_diff": adj[(mo, tag)][0] - adj[("LR", tag)][0], f"{tag}_lo": float(np.percentile(dd, 2.5)),
                                        f"{tag}_hi": float(np.percentile(dd, 97.5))})
                    arows.append(row)
    pd.DataFrame(srows).to_csv(os.path.join(A_RES, "error_strata.csv"), index=False)
    pd.DataFrame(arows).to_csv(os.path.join(A_RES, "error_adjusted.csv"), index=False)
    print("error_strata.csv", len(srows), "rows; error_adjusted.csv", len(arows), "rows")


# ------------------------------------------------------------------ reliability curves (R14)
def reliability():
    rows = []
    for d in AN.MAIN:
        for seed in range(5):
            for ng in ("1", "emb"):
                f = os.path.join(AN.SCORES, "curve", f"{d}__n{REF}__s{seed}__g{ng}__none.npz")
                if not os.path.exists(f):
                    continue
                z = np.load(f)
                for mo in sorted({k.split("__")[0] for k in z.files if not k.startswith("oov__")} - {"Majority"}):
                    pva = z[f"{mo}__val"].astype(np.float64)
                    cal = M.platt(LAB[f"{d}__yva"][:len(pva)], pva)
                    for k in z.files:
                        if not k.startswith(mo + "__"):
                            continue
                        es = k.split("__", 1)[1]
                        if es == "val" or es.startswith(("stress_", "full_")):
                            continue
                        y = AN.labels_for(d, es)
                        p = z[k].astype(np.float64)
                        for variant, pp in (("raw", p), ("platt", cal(p))):
                            for b, (mp, fp, sh) in enumerate(M.reliability(y, pp, n_bins=10)):
                                rows.append({"domain": d, "evalset": es, "model": mo, "seed": seed, "variant": variant, "bin": b,
                                             "mean_p": mp, "frac_pos": fp, "share": sh})
    df = pd.DataFrame(rows)
    if len(df):
        df["w_p"], df["w_f"] = df.mean_p * df.share, df.frac_pos * df.share
        g = df.groupby(["domain", "evalset", "model", "variant", "bin"]).agg(share=("share", "mean"), w_p=("w_p", "sum"), w_f=("w_f", "sum"),
                                                                              tot=("share", "sum"), seeds=("seed", "nunique")).reset_index()
        g["mean_p"], g["frac_pos"] = g.w_p / g.tot.where(g.tot > 0), g.w_f / g.tot.where(g.tot > 0)
        g.drop(columns=["w_p", "w_f", "tot"]).to_csv(os.path.join(A_RES, "reliability.csv"), index=False)
        print("reliability.csv", len(g), "rows")


# ------------------------------------------------------------------ cost (R22)
def cost():
    rows = []
    runs = [pd.read_csv(os.path.join(A_RES, f"runs_{d}.csv")) for d in AN.ALL if os.path.exists(os.path.join(A_RES, f"runs_{d}.csv"))]
    f = os.path.join(A_RES, "runs_minilm.csv")
    mini = pd.read_csv(f) if os.path.exists(f) else None
    enc = pd.read_csv(os.path.join(A_RES, "encode_log.csv")) if os.path.exists(os.path.join(A_RES, "encode_log.csv")) else None
    total = {}
    tune = [pd.read_csv(os.path.join(A_RES, f)) for f in sorted(os.listdir(A_RES)) if f.startswith(("tuning_", "retune_")) and f.endswith(".csv")]
    if tune:
        total["hyperparameter search (s)"] = float(sum(t.seconds.sum() for t in tune if "seconds" in t.columns))
    if runs:
        bow = pd.concat(runs, ignore_index=True)
        bow["n"] = bow["n"].astype(str)
        total["bag-of-words fits (CPU s)"] = float(bow.fit_cpu.sum())
        total["bag-of-words features (CPU s)"] = float(bow.drop_duplicates(["experiment", "domain", "n", "seed", "ngram", "level"]).feat_cpu.sum())
        c = bow[(bow.experiment == "curve") & (bow.model != "Majority")]
        g = c.groupby(["domain", "n", "model"]).agg(n_train=("n_train", "first"), n_features=("n_features", "mean"), feat_cpu=("feat_cpu", "mean"),
                                                    fit_cpu=("fit_cpu", "mean"), pred_cpu=("pred_cpu", "mean"), test_feat_cpu=("test_feat_cpu", "mean"),
                                                    n_test=("n_test", "first"), updates=("updates", "mean"), epochs=("epochs", "mean"),
                                                    runs=("seed", "nunique")).reset_index()
        g["train_cpu"] = g.feat_cpu + g.fit_cpu
        g["predict_ms_per_1000"] = 1000 * (g.pred_cpu + g.test_feat_cpu) / g.n_test * 1000
        g["encode_s_per_1000"] = np.nan
        rows.append(g)
    if mini is not None and enc is not None:
        mini["n"] = mini["n"].astype(str)
        total["encoder heads (CPU s)"] = float(mini.fit_cpu.sum())
        total["encoding (CPU s)"] = float(enc.cpu_seconds.sum())
        total["documents encoded"] = int(enc.n_docs.sum())
        per1000 = enc[enc.variant == "256orig"].groupby("domain").apply(lambda t: 1000 * t.cpu_seconds.sum() / t.n_docs.sum())
        c = mini[mini.experiment == "curve"]
        g = c.groupby(["domain", "n", "model"]).agg(n_train=("n_train", "first"), n_features=("n_features", "mean"), fit_cpu=("fit_cpu", "mean"),
                                                    pred_cpu=("pred_cpu", "mean"), n_test=("n_test", "first"), runs=("seed", "nunique")).reset_index()
        g["encode_s_per_1000"] = g.domain.map(per1000)
        g["feat_cpu"] = g.encode_s_per_1000 * g.n_train / 1000  # encoding the training documents
        g["train_cpu"] = g.feat_cpu + g.fit_cpu
        g["predict_ms_per_1000"] = 1000 * g.encode_s_per_1000 + 1000 * g.pred_cpu / g.n_test * 1000
        rows.append(g)
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(os.path.join(A_RES, "cost.csv"), index=False)
        json.dump(total, open(os.path.join(A_RES, "cost_total.json"), "w"), indent=1)
        print("cost.csv written;", total)


# ------------------------------------------------------------------ shift diagnostics for the tweets (S1, S3)
def shift_diagnostics():
    fe, ft = os.path.join(A_CACHE, "enc_tweets.pkl"), os.path.join(A_CACHE, "evaltok_tweets.pkl")
    if not (os.path.exists(fe) and os.path.exists(ft)):
        print("shift diagnostics skipped: the texts are not available")
        return
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    P = pickle.load(open(fe, "rb"))
    pool = P["texts"]["joined"]["train_fixed"]
    ypool = P["ytr"][P["fixed_idx"]]
    ev = dict(pickle.load(open(ft, "rb")))
    ev["val"] = ([t.split() for t in P["texts"]["joined"]["val"]], np.asarray(P["yva"]))  # the official validation split
    rows = []
    for e, (tok, y) in ev.items():
        other = [" ".join(t) for t in tok]
        for subset, ma, mb in (("all", np.ones(len(pool), bool), np.ones(len(other), bool)), ("positive", ypool == 1, y == 1), ("negative", ypool == 0, y == 0)):
            docs = [pool[i] for i in np.flatnonzero(ma)] + [other[i] for i in np.flatnonzero(mb)]
            lab = np.r_[np.zeros(int(ma.sum())), np.ones(int(mb.sum()))]
            aucs = []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(docs, lab):
                vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, min_df=2, sublinear_tf=True)
                xtr = vec.fit_transform([docs[i] for i in tr])
                clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(xtr, lab[tr])
                aucs.append(roc_auc_score(lab[te], clf.predict_proba(vec.transform([docs[i] for i in te]))[:, 1]))
            rows.append({"evalset": e, "subset": subset, "n_pool": int(ma.sum()), "n_eval": int(mb.sum()), "auc": float(np.mean(aucs)),
                         "auc_min": float(np.min(aucs)), "auc_max": float(np.max(aucs))})
    pd.DataFrame(rows).to_csv(os.path.join(A_RES, "shift_diagnostics.csv"), index=False)
    print(pd.DataFrame(rows).round(3).to_string())
    # the words whose document frequency differs most between the pool and the official test split
    from collections import Counter

    def docfreq(docs):
        c = Counter()
        for t in docs:
            c.update(set(t))
        return c
    dpool = docfreq([t.split() for t in pool])
    dfs = {e: docfreq(tok) for e, (tok, _) in ev.items()}
    n_pool, n_ev = len(pool), {e: len(tok) for e, (tok, _) in ev.items()}
    words = set(dpool) | set(dfs["test"])
    diff = {w: dfs["test"][w] / n_ev["test"] - dpool[w] / n_pool for w in words}
    top = sorted(words, key=lambda w: (-abs(diff[w]), w))[:40]
    trows = [{"rank": i + 1, "token": w, "df_pool": dpool[w] / n_pool, "df_idtest": dfs["idtest"][w] / n_ev["idtest"],
              "df_test": dfs["test"][w] / n_ev["test"], "diff_test_minus_pool": diff[w]} for i, w in enumerate(top)]
    pd.DataFrame(trows).to_csv(os.path.join(A_RES, "shift_tokens.csv"), index=False)
    print("shift_tokens.csv:", ", ".join(top[:15]))


if __name__ == "__main__":
    only = [x for x in os.environ.get("SA_EXTRA", "").split(",") if x]
    for fn in (deletion_summary, truncation, errors_by_wordpieces, error_strata, reliability, cost, shift_diagnostics):
        if not only or fn.__name__ in only:
            fn()
