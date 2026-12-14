"""Experiment design of Paper A (second version of the protocol).

Reference setting: n = 20,000 training documents, clean text, word unigrams.
Each analysis changes one factor at a time from the reference:
  E1  learning curves: n in {50, 100, 200, 500, 1k, 2k, 5k, 10k, 20k} and, for the
      review domains, the whole pool of 50,000 documents
  E2  ablation: unigrams vs unigrams+bigrams at n = 2,000 and 20,000
  E3  word dropout p in {0.1, 0.2, 0.3, 0.5}: test-only and train+test
  E4  rare-word removal (training document frequency < k), k in {2, 5, 10, 25, 50}:
      test-only and train+test
  E5  cross-domain transfer, reference models
  E6  error analysis on the reference predictions
Sampling: every seed draws its training set of every size from the whole
training pool of the domain (stratified by class), so that the seeds of one
size are different training samples. The pools hold 50,000 documents for the
review domains and 20,000 for the tweets; a tweet run with 20,000 documents
therefore uses the whole pool in every seed.
Tweets: the 4,942 training tweets outside the pool form an in-distribution test
set (same class proportions and period as the training pool); the official
TweetEval test split is the second, shifted test set.
Short-text control: the domains yelp20 and amazon20 are the review domains with
every document cut to its first 20 word tokens (training, validation and test).
Hyperparameters: six configurations per model, selected once per domain at the
reference setting (seed 0) on validation macro-F1 and reused everywhere; if the
selected value of a numerical parameter lies at the edge of its grid, the grid
is extended by half-decade steps (at most four) until it is interior.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

import sa_data as SD
import sa_models as SM

SMALL_SIZES = [50, 100, 200]          # no validation data: models with fixed hyperparameters only, no MLP
SIZES = [500, 1000, 2000, 5000, 10000, 20000]
REF_N = 20000
SEEDS = [0, 1, 2, 3, 4]
STRESS_SEEDS = [0, 1, 2]  # train+test stress tests retrain every model, so three runs
DROPOUT_P = [0.1, 0.2, 0.3, 0.5]
RARE_K = [2, 5, 10, 25, 50]
STRESS_SUB = 2000
VAL_MAX = 2000
TWEET_POOL = 20000
SHORT_TOKENS = 20
BOW_MODELS = ["Majority", "NB", "LR", "MLP"]
CONTROL_MODELS = ["LR-count"]
ALL_DOMAINS = ["yelp", "amazon", "tweets", "yelp20", "amazon20"]


def val_n(n, n_val):
    """Validation documents of a run with n training documents: a quarter of n, but at least 200 and at most 2,000."""
    return int(max(200, min(VAL_MAX, n // 4, n_val)))


def _strat_perm(y, rng):
    """Permutation that interleaves classes so any prefix is ~stratified."""
    idx = [rng.permutation(np.flatnonzero(y == c)) for c in (0, 1)]
    frac = len(idx[1]) / len(y)
    out, i0, i1 = [], 0, 0
    for k in range(len(y)):
        if (i1 < len(idx[1])) and (i1 < frac * (k + 1) or i0 >= len(idx[0])):
            out.append(idx[1][i1]); i1 += 1
        else:
            out.append(idx[0][i0]); i0 += 1
    return np.array(out)


class Domain:
    """Texts, token lists, labels and index sets of one domain.

    Evaluation sets (self.eval_sets): 'test' is the official test set; the tweets also
    have 'idtest', the training tweets outside the pool. self.stress maps each
    evaluation set to its fixed stress subset of 2,000 documents.
    """

    def __init__(self, name, data_dir):
        base = name[:-2] if name.endswith("20") else name
        self.name, self.base, self.short = name, base, name.endswith("20")
        d = SD.load_domain(base, data_dir)
        rng = np.random.default_rng(SD.DATA_SEED + 7)
        tr = d["train"].iloc[rng.permutation(len(d["train"]))].reset_index(drop=True)
        va, te = d["val"], d["test"]
        tr_tok = [SD.tokenize(t) for t in tr.text]
        self.val_order = _strat_perm(va.label.to_numpy(), rng)
        stress_test = np.sort(_strat_perm(te.label.to_numpy(), rng)[:STRESS_SUB])
        self.n_dup_removed = 0
        idtest = None
        if base == "tweets":  # in-distribution test set: the training tweets outside the pool
            pool_keys = {" ".join(t) for t in tr_tok[:TWEET_POOL]}
            keep = [i for i in range(TWEET_POOL, len(tr)) if " ".join(tr_tok[i]) not in pool_keys]
            self.n_dup_removed = len(tr) - TWEET_POOL - len(keep)
            idtest = tr.iloc[keep].reset_index(drop=True)
            id_tok = [tr_tok[i] for i in keep]
            tr, tr_tok = tr.iloc[:TWEET_POOL].reset_index(drop=True), tr_tok[:TWEET_POOL]
        self.tr, self.va, self.te = tr, va, te
        self.tr_tok = tr_tok
        self.va_tok = [SD.tokenize(t) for t in va.text]
        self.te_tok = [SD.tokenize(t) for t in te.text]
        self.ytr, self.yva, self.yte = tr.label.to_numpy(), va.label.to_numpy(), te.label.to_numpy()
        self.eval_sets = {"test": (self.te_tok, self.yte)}
        self.eval_text = {"test": te.text.tolist()}
        self.stress = {"test": stress_test}
        if idtest is not None:
            yid = idtest.label.to_numpy()
            self.eval_sets["idtest"] = (id_tok, yid)
            self.eval_text["idtest"] = idtest.text.tolist()
            rng2 = np.random.default_rng(SD.DATA_SEED + 8)
            self.stress["idtest"] = np.sort(_strat_perm(yid, rng2)[:STRESS_SUB])
        if self.short:  # short-text control: every document cut to its first 20 word tokens
            k = SHORT_TOKENS
            self.tr_tok = [t[:k] for t in self.tr_tok]
            self.va_tok = [t[:k] for t in self.va_tok]
            self.te_tok = [t[:k] for t in self.te_tok]
            self.eval_sets = {"test": (self.te_tok, self.yte)}

    # ---- texts for the encoder
    def texts(self, part, form):
        """Texts of 'train', 'val' or an evaluation set in the form 'orig' (normalised original text;
        cut after the 20th token in the short-text control) or 'joined' (the word tokens joined by spaces)."""
        toks = {"train": self.tr_tok, "val": self.va_tok}.get(part) or self.eval_sets[part][0]
        if form == "joined":
            return [" ".join(t) for t in toks]
        raw = {"train": self.tr.text.tolist(), "val": self.va.text.tolist()}.get(part) or self.eval_text[part]
        if self.short:
            return [SD.first_tokens_text(t, SHORT_TOKENS) for t in raw]
        return [SD.normalise(t) for t in raw]

    def train_idx(self, n, seed):
        if n == "full":
            return np.arange(len(self.tr))
        return SD.subsample(self.tr, n, seed)

    def fixed_idx(self):
        """The first 20,000 documents of the pool: the fixed training set of the encoder's stress tests and ablation."""
        return np.arange(min(REF_N, len(self.tr)))

    def val_idx(self, n):
        k = val_n(len(self.tr) if n == "full" else n, len(self.yva))
        return self.val_order[:k]


def card(dom: Domain) -> dict:
    lens = [len(t) for t in dom.tr_tok]
    out = {"domain": dom.name, "train_pool": len(dom.tr), "val": len(dom.va), "test": len(dom.te),
           "pos_rate_train": float(dom.ytr.mean()), "pos_rate_val": float(dom.yva.mean()),
           "pos_rate_test": float(dom.yte.mean()),
           "mean_tokens": float(np.mean(lens)), "median_tokens": float(np.median(lens)),
           "mean_tokens_val": float(np.mean([len(t) for t in dom.va_tok])),
           "mean_tokens_test": float(np.mean([len(t) for t in dom.te_tok])),
           "vocab_pool": len(SD.doc_freq(dom.tr_tok)), "idtest": 0, "pos_rate_idtest": np.nan,
           "mean_tokens_idtest": np.nan, "idtest_duplicates_removed": dom.n_dup_removed}
    if "idtest" in dom.eval_sets:
        tok, y = dom.eval_sets["idtest"]
        out.update({"idtest": len(y), "pos_rate_idtest": float(y.mean()), "mean_tokens_idtest": float(np.mean([len(t) for t in tok]))})
    return out


def deletion_stats(before, after, vocab):
    """Tokens and in-vocabulary tokens before and after a perturbation, and the documents left empty."""
    nb = sum(len(d) for d in before)
    na = sum(len(d) for d in after)
    vb = sum(1 for d in before for t in d if t in vocab)
    va = sum(1 for d in after for t in d if t in vocab)
    return {"n_docs": len(before), "tokens_before": nb, "tokens_after": na, "invocab_before": vb, "invocab_after": va,
            "empty_before": sum(1 for d in before if not d), "empty_after": sum(1 for d in after if not d)}


# ----------------------------------------------------------------------------
def run_bow(dom, tr_idx, seed, best, models, eval_sets, ngram=1, tr_docs=None, va_docs=None,
            n_label=None, extra=None, schedule="updates", with_val=True):
    """Fit the features and the models on dom.tr[tr_idx] and score every evaluation set.

    eval_sets: dict name -> token lists. Returns (rows, scores, oov): one row per model with
    the costs of the run, scores[(model, eval set)] = P(y = 1) as float32, and the share of
    tokens of each evaluation set that are not in the vocabulary of the run. If with_val, the
    validation documents of the run are scored as the evaluation set 'val'.
    """
    docs = tr_docs if tr_docs is not None else [dom.tr_tok[i] for i in tr_idx]
    ytr = dom.ytr[tr_idx]
    n = n_label if n_label is not None else len(tr_idx)
    need_val = with_val or "MLP" in models
    fdict, yva = {}, None
    t0, c0 = time.time(), time.process_time()
    feats = SM.Features(ngram).fit(docs)
    tr_counts, tr_tfidf = feats.transform(docs)
    fdict = {"tr_counts": tr_counts, "tr_tfidf": tr_tfidf}
    t_feat, c_feat = time.time() - t0, time.process_time() - c0
    vocab = set(feats.cv.vocabulary_)
    cache, oov, t_tr = {}, {}, {}
    if need_val:
        vi = dom.val_idx(n)
        vdocs = va_docs if va_docs is not None else [dom.va_tok[i] for i in vi]
        yva = dom.yva[vi]
        va_counts, va_tfidf = feats.transform(vdocs)
        fdict.update({"va_counts": va_counts, "va_tfidf": va_tfidf})
        if with_val:
            cache["val"] = {"counts": va_counts, "tfidf": va_tfidf}
    for es, edocs in eval_sets.items():
        c1 = time.process_time()
        c, tf = feats.transform(edocs)
        t_tr[es] = time.process_time() - c1
        cache[es] = {"counts": c, "tfidf": tf}
        if ngram == 1:
            ntok = sum(len(d) for d in edocs)
            oov[es] = sum(1 for d in edocs for t in d if t not in vocab) / max(ntok, 1)
    rows, scores = [], {}
    for name in models:
        cfg = best.get(name, {})
        predictor, info = SM.fit_score(name, cfg, seed, ytr, yva, feats=fdict, schedule=schedule)
        pred_cpu = np.nan
        for es in cache:
            c1 = time.process_time()
            scores[(name, es)] = np.asarray(predictor(cache[es]), dtype=np.float32)
            if es == "test":
                pred_cpu = time.process_time() - c1
        row = {"domain": dom.name, "n": n, "seed": seed, "model": name, "ngram": ngram, "config": json.dumps(cfg),
               "schedule": schedule if name == "MLP" else "", "n_train": len(tr_idx), "n_val": len(yva) if yva is not None else 0,
               "n_features": len(vocab), "feat_seconds": t_feat, "feat_cpu": c_feat,
               "test_feat_cpu": t_tr.get("test", np.nan), "pred_cpu": pred_cpu, "n_test": len(eval_sets.get("test", []))}
        row.update(info)
        if extra:
            row.update(extra)
        rows.append(row)
    return rows, scores, oov


ROW_COLS = ["experiment", "domain", "n", "seed", "model", "ngram", "level", "config", "schedule", "n_train", "n_val",
            "n_features", "feat_seconds", "feat_cpu", "test_feat_cpu", "pred_cpu", "n_test", "fit_seconds", "fit_cpu",
            "n_iter", "batch", "max_epochs", "patience", "epochs", "updates", "best_epoch", "val_f1_first", "val_f1_best"]


def append(rows, path, cols=None):
    """Append rows with a fixed list of columns, so that the file always parses."""
    if rows:
        pd.DataFrame(rows).reindex(columns=cols or ROW_COLS).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def save_scores(scores, oov, path):
    arrs = {f"{m}__{e}": v for (m, e), v in scores.items()}
    arrs.update({f"oov__{e}": np.float32(v) for e, v in oov.items()})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrs)


def score_path(cache, experiment, domain, n, seed, ngram=1, level="none"):
    return os.path.join(cache, "scores", experiment, f"{domain}__n{n}__s{seed}__g{ngram}__{level}.npz")


# ---------------------------------------------------------------------------- tuning
def _val_f1(y, p1):
    from sklearn.metrics import f1_score
    return float(f1_score(y, (p1 >= 0.5).astype(int), average="macro"))


def _grid_value(i):
    """Value number i of the sequence ..., 0.1, 0.3, 1, 3, 10, 30, ... (i = 0 is 1)."""
    return float(f"{(1, 3)[i % 2] * 10.0 ** (i // 2):.6g}")


def _grid_index(v):
    i = int(round(2 * np.log10(v)))
    assert abs(_grid_value(i) - v) < 1e-9 * max(1.0, v), v
    return i


def tune_model(name, grid, seed, ytr, yva, fdict, vdict, schedule="updates", extend=True, log=None, tag=None):
    """Validation macro-F1 of every configuration of `grid`.

    While the best value of a numerical parameter lies at an edge of the grid, the grid is
    extended by one value of the sequence 0.1, 0.3, 1, 3, ... on that side (at most
    MAX_EXTENSION values on a side). Ties keep the smallest value (for the MLP, the first
    architecture of the grid). Returns (best configuration, its predictor, its info, rows).
    """
    rows, tried = [], {}
    par = SM.GRID_PARAM.get(name)

    def run(cfg, ext=0):
        key = json.dumps(cfg)
        if key not in tried:
            predictor, info = SM.fit_score(name, cfg, seed, ytr, yva, feats=fdict if name != "MiniLM-LR" else None,
                                           emb=fdict if name == "MiniLM-LR" else None, schedule=schedule)
            f1 = _val_f1(yva, predictor(vdict))
            tried[key] = (f1, predictor, info, cfg)
            r = {"model": name, "config": key, "val_macro_f1": f1, "seconds": info["fit_seconds"], "extended": ext}
            if tag:
                r.update(tag)
            rows.append(r)
            if log:
                print(*log, name, cfg, round(f1, 4), flush=True)

    def best_key():
        # highest validation macro-F1; ties: the smallest value, or the first configuration of the grid
        keys = list(tried)
        return max(keys, key=lambda k: (tried[k][0], -tried[k][3][par] if par else -keys.index(k)))

    for c in grid:
        run(dict(c))
    if extend and par is not None:
        rest = {k: v for k, v in grid[0].items() if k != par}
        n_lo = n_hi = 0
        while True:
            vals = sorted(tried[k][3][par] for k in tried)
            bv = tried[best_key()][3][par]
            if bv == vals[-1] and n_hi < SM.MAX_EXTENSION:
                run(dict(rest, **{par: _grid_value(_grid_index(vals[-1]) + 1)}), ext=1)
                n_hi += 1
            elif bv == vals[0] and n_lo < SM.MAX_EXTENSION:
                run(dict(rest, **{par: _grid_value(_grid_index(vals[0]) - 1)}), ext=-1)
                n_lo += 1
            else:
                break
    f1, predictor, info, cfg = tried[best_key()]
    return cfg, predictor, info, rows
