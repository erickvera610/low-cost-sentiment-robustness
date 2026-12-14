"""Bag-of-words experiments of Paper A, one domain per process.

    DOMAIN=yelp STAGES=tune,e1,e2,tt,controls python code/run_bow.py

Stages (each skips the runs whose score file exists, so a run can be resumed):
  tune      six configurations per model at the reference setting (seed 0), with
            grid extension at the edges -> results/tuning_<domain>.csv and
            results/selected_<domain>.json
  e1        learning curves; at the reference size also the cross-domain
            evaluations (E5) and the test-only stress evaluations (E3/E4) on the
            stress subsets and, for the seeds of the train-and-test runs, on the
            perturbed full evaluation sets
  e2        unigrams+bigrams at 2,000 and 20,000 documents, with the selected
            and with re-tuned hyperparameters
  tt        E3/E4 with the perturbation applied to training, validation and
            evaluation documents (every model retrained)
  controls  E1b (MLP with a budget fixed in epochs, with and without early
            stopping), E1c (naive Bayes and logistic regression re-tuned in every
            run) and, for the tweets, the models trained with class weights and
            the regularisation path of naive Bayes and logistic regression at
            the reference setting
  smallpath every grid configuration of NB, LR and LR-count at the sizes without
            validation data (50, 100, 200); not part of the default stages
Outputs: one row per fitted model in results/runs_<domain>.csv (costs, epochs,
updates), the scores P(y = 1) of every evaluation set in
$CS_WORKDIR/.cache/paperA/scores/<experiment>/, and the token counts of the
perturbations in results/deletion_<domain>.csv. Metrics are computed from the
scores by code/sa_analysis.py. The short-text controls (yelp20, amazon20) run
the stages tune and e1 only. Every library uses one thread.
"""
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_A_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import sa_data as SD  # noqa: E402
import sa_experiments as SE  # noqa: E402
import sa_models as SM  # noqa: E402

W = os.environ["CS_WORKDIR"]
DATA = os.path.join(W, ".cache", "data")
A_RES = os.path.join(ROOT, "results")
A_CACHE = os.path.join(W, ".cache", "paperA")
os.makedirs(A_RES, exist_ok=True)
os.makedirs(A_CACHE, exist_ok=True)
name = os.environ["DOMAIN"]
stages = [x for x in os.environ.get("STAGES", "tune,e1,e2,tt,controls").split(",") if x]
RUNS = os.path.join(A_RES, f"runs_{name}.csv")
DEL = os.path.join(A_RES, f"deletion_{name}.csv")
TUNE = os.path.join(A_RES, f"tuning_{name}.csv")
SEL = os.path.join(A_RES, f"selected_{name}.json")
RETUNE = os.path.join(A_RES, f"retune_{name}.csv")
MAIN = name in SD.DOMAINS
t0 = time.time()
d = SE.Domain(name, DATA)
print(name, "loaded", round(time.time() - t0), "s", SE.card(d), flush=True)


def sp(exp, n, seed, ngram=1, level="none"):
    return SE.score_path(A_CACHE, exp, name, n, seed, ngram, level)


def fdict_for(tr_idx, n, ngram=1, tr_docs=None, va_docs=None):
    docs = tr_docs if tr_docs is not None else [d.tr_tok[i] for i in tr_idx]
    vi = d.val_idx(n)
    vdocs = va_docs if va_docs is not None else [d.va_tok[i] for i in vi]
    feats = SM.Features(ngram).fit(docs)
    trc, trt = feats.transform(docs)
    vac, vat = feats.transform(vdocs)
    return feats, {"tr_counts": trc, "tr_tfidf": trt, "va_counts": vac, "va_tfidf": vat}, {"counts": vac, "tfidf": vat}, d.yva[vi]


# ------------------------------------------------------------------ tuning at the reference setting
if "tune" in stages and not os.path.exists(SEL):
    tr_idx = d.train_idx(SE.REF_N, 0)
    feats, fd, vd, yva = fdict_for(tr_idx, SE.REF_N)
    best, rows = {}, []
    for mo in ["NB", "LR", "MLP", "LR-count"]:
        cfg, _, _, r = SE.tune_model(mo, SM.GRIDS[mo], 0, d.ytr[tr_idx], yva, fd, vd, log=(name, "tune"), tag={"domain": name})
        best[mo] = cfg
        rows += r
    pd.DataFrame(rows).to_csv(TUNE, index=False)
    json.dump(best, open(SEL, "w"), indent=1)
    del feats, fd, vd
    print(name, "selected", best, round(time.time() - t0), "s", flush=True)
best = json.load(open(SEL))
best = {m: ({"hidden": tuple(c["hidden"])} if "hidden" in c else c) for m, c in best.items()}


def perturbed(docs, kind, level, seed, dfreq):
    return SD.word_dropout(docs, level, seed) if kind == "wd" else SD.remove_rare(docs, dfreq, level)


LEVELS = [("wd", p) for p in SE.DROPOUT_P] + [("rare", k) for k in SE.RARE_K]

# ------------------------------------------------------------------ E1 (+ E5 and the test-only side of E3/E4)
if "e1" in stages:
    others = {}
    if MAIN:  # evaluation sets of the other domains for the cross-domain evaluation
        for o in SD.DOMAINS:
            f = os.path.join(A_CACHE, f"evaltok_{o}.pkl")
            if o == name:
                if not os.path.exists(f):
                    pickle.dump({e: (tok, y) for e, (tok, y) in d.eval_sets.items()}, open(f, "wb"))
            else:
                assert os.path.exists(f), f"run code/prep_domains.py first ({f} is missing)"
                others[o] = pickle.load(open(f, "rb"))
    sizes = SE.SMALL_SIZES + SE.SIZES + (["full"] if name != "tweets" else [])  # the tweet pool has 20,000 documents
    for seed in SE.SEEDS:
        for n in sizes:
            if os.path.exists(sp("curve", n, seed)):
                continue
            small = n in SE.SMALL_SIZES
            models = ["Majority", "NB", "LR", "LR-count"] if small else ["Majority", "NB", "LR", "MLP", "LR-count"]
            tr_idx = d.train_idx(n, seed)
            es = {e: tok for e, (tok, _) in d.eval_sets.items()}
            drows = []
            if n == SE.REF_N and MAIN:
                for o, sets in others.items():
                    for e, (tok, _) in sets.items():
                        es[f"xdom_{o}_{e}"] = tok
                tr_docs = [d.tr_tok[i] for i in tr_idx]
                dfreq = SD.doc_freq(tr_docs)
                vocab = set(dfreq)
                for e, (tok, _) in d.eval_sets.items():
                    sdocs = [tok[i] for i in d.stress[e]]
                    es[f"stress_{e}_clean"] = sdocs
                    for kind, lev in LEVELS:
                        pdocs = perturbed(sdocs, kind, lev, seed, dfreq)
                        es[f"stress_{e}_{kind}_{lev}"] = pdocs
                        drows.append(dict(SE.deletion_stats(sdocs, pdocs, vocab), domain=name, seed=seed, setting="test-only",
                                          part=f"stress_{e}", kind=kind, level=lev))
                    if seed in SE.STRESS_SEEDS:  # the perturbed full sets of the train-and-test runs
                        for kind, lev in LEVELS:
                            pdocs = perturbed(tok, kind, lev, seed + 100, dfreq)
                            es[f"full_{e}_{kind}_{lev}"] = pdocs
                            drows.append(dict(SE.deletion_stats(tok, pdocs, vocab), domain=name, seed=seed, setting="test-only",
                                              part=f"full_{e}", kind=kind, level=lev))
            rows, scores, oov = SE.run_bow(d, tr_idx, seed, best, models, es, n_label=n,
                                           extra={"experiment": "curve", "level": "none"}, with_val=not small)
            SE.save_scores(scores, oov, sp("curve", n, seed))
            SE.append(rows, RUNS)
            SE.append(drows, DEL, cols=["domain", "seed", "setting", "part", "kind", "level", "n_docs", "tokens_before", "tokens_after",
                                        "invocab_before", "invocab_after", "empty_before", "empty_after"])
        print(name, "e1 seed", seed, "done", round(time.time() - t0), "s", flush=True)
    del others

# ------------------------------------------------------------------ E2: unigrams + bigrams
if "e2" in stages and MAIN:
    es = {e: tok for e, (tok, _) in d.eval_sets.items()}
    for seed in SE.SEEDS:
        for n in [2000, SE.REF_N]:
            tr_idx = d.train_idx(n, seed)
            if not os.path.exists(sp("ablation", n, seed, 2)):
                rows, scores, oov = SE.run_bow(d, tr_idx, seed, best, ["NB", "LR", "MLP"], es, ngram=2, n_label=n,
                                               extra={"experiment": "ablation", "level": "none"})
                SE.save_scores(scores, oov, sp("ablation", n, seed, 2))
                SE.append(rows, RUNS)
            if not os.path.exists(sp("ablation_retuned", n, seed, 2)):  # re-tuned on the bigram features of this run
                feats, fd, vd, yva = fdict_for(tr_idx, n, ngram=2)
                ev = {e: dict(zip(("counts", "tfidf"), feats.transform(tok))) for e, tok in es.items()}
                scores, rrows = {}, []
                for mo in ("NB", "LR"):
                    cfg, pred, info, r = SE.tune_model(mo, SM.GRIDS[mo], seed, d.ytr[tr_idx], yva, fd, vd,
                                                       tag={"domain": name, "n": n, "seed": seed, "ngram": 2, "experiment": "ablation_retuned"})
                    rrows += r
                    for e in ev:
                        scores[(mo, e)] = np.asarray(pred(ev[e]), dtype=np.float32)
                    scores[(mo, "val")] = np.asarray(pred(vd), dtype=np.float32)
                    SE.append([dict(info, experiment="ablation_retuned", domain=name, n=n, seed=seed, model=mo, ngram=2, level="none",
                                    config=json.dumps(cfg), n_train=len(tr_idx), n_val=len(yva))], RUNS)
                SE.save_scores(scores, {}, sp("ablation_retuned", n, seed, 2))
                SE.append(rrows, RETUNE, cols=["experiment", "domain", "n", "seed", "ngram", "model", "config", "val_macro_f1", "seconds", "extended"])
        print(name, "e2 seed", seed, "done", round(time.time() - t0), "s", flush=True)

# ------------------------------------------------------------------ E3/E4: train-and-test perturbations
if "tt" in stages and MAIN:
    for seed in SE.STRESS_SEEDS:
        tr_idx = d.train_idx(SE.REF_N, seed)
        tr_docs = [d.tr_tok[i] for i in tr_idx]
        va_docs = [d.va_tok[i] for i in d.val_idx(SE.REF_N)]
        dfreq = SD.doc_freq(tr_docs)
        vocab = set(dfreq)
        for kind, lev in LEVELS:
            if os.path.exists(sp(f"{kind}_traintest", SE.REF_N, seed, 1, lev)):
                continue
            ptr = perturbed(tr_docs, kind, lev, seed, dfreq)
            pva = perturbed(va_docs, kind, lev, seed + 200, dfreq)
            es, drows = {}, [dict(SE.deletion_stats(tr_docs, ptr, vocab), domain=name, seed=seed, setting="train+test", part="train", kind=kind, level=lev)]
            for e, (tok, _) in d.eval_sets.items():
                es[e] = perturbed(tok, kind, lev, seed + 100, dfreq)
                drows.append(dict(SE.deletion_stats(tok, es[e], vocab), domain=name, seed=seed, setting="train+test", part=f"full_{e}", kind=kind, level=lev))
            rows, scores, oov = SE.run_bow(d, tr_idx, seed, best, ["NB", "LR", "MLP"], es, tr_docs=ptr, va_docs=pva, n_label=SE.REF_N,
                                           extra={"experiment": f"{kind}_traintest", "level": lev})
            SE.save_scores(scores, oov, sp(f"{kind}_traintest", SE.REF_N, seed, 1, lev))
            SE.append(rows, RUNS)
            SE.append(drows, DEL, cols=["domain", "seed", "setting", "part", "kind", "level", "n_docs", "tokens_before", "tokens_after",
                                        "invocab_before", "invocab_after", "empty_before", "empty_after"])
        print(name, "train+test seed", seed, "done", round(time.time() - t0), "s", flush=True)

# ------------------------------------------------------------------ controls
if "controls" in stages and MAIN:
    es = {e: tok for e, (tok, _) in d.eval_sets.items()}
    for seed in SE.SEEDS:
        for n in SE.SIZES:
            tr_idx = d.train_idx(n, seed)
            # E1b: the MLP with a budget fixed in epochs, with and without early stopping
            for sch in ("epochs", "epochs-nostop"):
                if n <= 10000 and not os.path.exists(sp(f"curve_mlp_{sch}", n, seed)):
                    rows, scores, oov = SE.run_bow(d, tr_idx, seed, best, ["MLP"], es, n_label=n, schedule=sch,
                                                   extra={"experiment": f"curve_mlp_{sch}", "level": "none"}, with_val=False)
                    SE.save_scores(scores, oov, sp(f"curve_mlp_{sch}", n, seed))
                    SE.append(rows, RUNS)
            # E1c: naive Bayes and logistic regression re-tuned on the validation documents of the run
            if not os.path.exists(sp("curve_retuned", n, seed)):
                feats, fd, vd, yva = fdict_for(tr_idx, n)
                ev = {e: dict(zip(("counts", "tfidf"), feats.transform(tok))) for e, tok in es.items()}
                scores, rrows = {}, []
                for mo in ("NB", "LR"):
                    cfg, pred, info, r = SE.tune_model(mo, SM.GRIDS[mo], seed, d.ytr[tr_idx], yva, fd, vd,
                                                       tag={"domain": name, "n": n, "seed": seed, "ngram": 1, "experiment": "curve_retuned"})
                    rrows += r
                    for e in ev:
                        scores[(mo, e)] = np.asarray(pred(ev[e]), dtype=np.float32)
                    scores[(mo, "val")] = np.asarray(pred(vd), dtype=np.float32)
                    SE.append([dict(info, experiment="curve_retuned", domain=name, n=n, seed=seed, model=mo, ngram=1, level="none",
                                    config=json.dumps(cfg), n_train=len(tr_idx), n_val=len(yva))], RUNS)
                SE.save_scores(scores, {}, sp("curve_retuned", n, seed))
                SE.append(rrows, RETUNE, cols=["experiment", "domain", "n", "seed", "ngram", "model", "config", "val_macro_f1", "seconds", "extended"])
            # class weights (the tweet training data are split 72/28)
            if name == "tweets" and not os.path.exists(sp("curve_balanced", n, seed)):
                bal = {m: dict(c, balanced=True) for m, c in best.items()}
                rows, scores, oov = SE.run_bow(d, tr_idx, seed, bal, ["NB", "LR", "MLP"], es, n_label=n,
                                               extra={"experiment": "curve_balanced", "level": "none"})
                SE.save_scores(scores, oov, sp("curve_balanced", n, seed))
                SE.append(rows, RUNS)
        print(name, "controls seed", seed, "done", round(time.time() - t0), "s", flush=True)
# ------------------------------------------------------------------ regularisation path (tweets)
if "controls" in stages and name == "tweets":
    # every value of the regularisation parameter that the reference search tried, on both tweet test sets: does the
    # value selected on in-distribution validation data also suit the shifted test split? (The reference training set
    # of the tweets is the whole pool, so one run per value.)
    es = {e: tok for e, (tok, _) in d.eval_sets.items()}
    tr_idx = d.train_idx(SE.REF_N, 0)
    tried = pd.read_csv(TUNE)
    for mo in ("NB", "LR", "LR-count"):
        par = SM.GRID_PARAM[mo]
        for cfg in sorted((json.loads(c) for c in tried[tried.model == mo].config), key=lambda c: c[par]):
            level = f"{mo}@{par}={cfg[par]:g}"
            if os.path.exists(sp("reg_path", SE.REF_N, 0, 1, level)):
                continue
            rows, scores, oov = SE.run_bow(d, tr_idx, 0, {mo: cfg}, [mo], es, n_label=SE.REF_N,
                                           extra={"experiment": "reg_path", "level": level})
            SE.save_scores(scores, oov, sp("reg_path", SE.REF_N, 0, 1, level))
            SE.append(rows, RUNS)
    print(name, "regularisation path done", round(time.time() - t0), "s", flush=True)
# ------------------------------------------------------------------ sensitivity at the sizes without validation data
if "smallpath" in stages:
    # The runs with 50, 100 and 200 documents have no validation documents and use the configuration selected with
    # 20,000 documents. This control fits every configuration of the grids of NB, LR and LR-count at these sizes, on
    # the training samples of the learning curves, so that the analysis can show whether another fixed configuration
    # would change the comparison of the models (it selects nothing: every configuration is reported).
    es = {e: tok for e, (tok, _) in d.eval_sets.items()}
    for seed in SE.SEEDS:
        for n in SE.SMALL_SIZES:
            todo = []
            for mo in ("NB", "LR", "LR-count"):
                par = SM.GRID_PARAM[mo]
                for cfg in SM.GRIDS[mo]:
                    level = f"{mo}@{par}={cfg[par]:g}"
                    if not os.path.exists(sp("small_path", n, seed, 1, level)):
                        todo.append((mo, dict(cfg), level))
            if not todo:
                continue
            tr_idx = d.train_idx(n, seed)
            docs = [d.tr_tok[i] for i in tr_idx]
            feats = SM.Features(1).fit(docs)
            trc, trt = feats.transform(docs)
            fd = {"tr_counts": trc, "tr_tfidf": trt}
            ev = {e: dict(zip(("counts", "tfidf"), feats.transform(tok))) for e, tok in es.items()}
            for mo, cfg, level in todo:
                pred, info = SM.fit_score(mo, cfg, seed, d.ytr[tr_idx], None, feats=fd)
                scores = {(mo, e): np.asarray(pred(ev[e]), dtype=np.float32) for e in ev}
                SE.save_scores(scores, {}, sp("small_path", n, seed, 1, level))
                SE.append([dict(info, experiment="small_path", domain=name, n=n, seed=seed, model=mo, ngram=1, level=level,
                                config=json.dumps(cfg), n_train=len(tr_idx), n_val=0, n_features=trc.shape[1])], RUNS)
        print(name, "small-sample path seed", seed, "done", round(time.time() - t0), "s", flush=True)
print(name, "ALL DONE", stages, round(time.time() - t0), "s", flush=True)
