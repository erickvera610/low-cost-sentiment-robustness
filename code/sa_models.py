"""Models for Paper A (sentiment reliability under scarcity and vocabulary change).

All bag-of-words models share the same feature extraction: word unigrams (or
unigrams + bigrams for the ablation), vocabulary fitted on the training
documents only and capped at the most frequent MAX_FEATURES[n-gram] entries.
  * Majority class baseline
  * Multinomial Naive Bayes on term counts
  * Logistic regression on sublinear TF-IDF (L2-normalised rows)
  * Multilayer perceptron (1-3 hidden layers) on the same TF-IDF rows,
    implemented in PyTorch with a sparse first layer (EmbeddingBag)
  * Control: logistic regression on the term counts that naive Bayes uses
  * Reference: frozen all-MiniLM-L6-v2 sentence embeddings + logistic regression
Every tunable model has a grid of six hyperparameter configurations.
A configuration with "balanced": true trains the model with class weights
n / (2 n_c) (naive Bayes: with a uniform class prior).
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from torch import nn

MAX_FEATURES = {1: 100_000, 2: 200_000}
GRIDS = {
    "NB": [{"alpha": a} for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)],
    "LR": [{"C": c} for c in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)],
    "MLP": [{"hidden": h} for h in ((128,), (256,), (128, 128), (256, 256),
                                    (128, 128, 128), (256, 256, 256))],
    "LR-count": [{"C": c} for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)],
    "MiniLM-LR": [{"C": c} for c in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)],
}
# the tuned parameter of each model and the factor of one grid step (half a decade)
GRID_PARAM = {"NB": "alpha", "LR": "C", "LR-count": "C", "MiniLM-LR": "C"}
GRID_STEP = 10 ** 0.5
MAX_EXTENSION = 4
# Every reported run uses one thread for every numerical library (see the README).
torch.set_num_threads(int(os.environ.get("SA_TORCH_THREADS", "1")))
REF_UPDATES = 940  # optimiser updates of the MLP at the reference size: ceil(20,000 / 256) x 12


def mlp_schedule(n, kind="updates"):
    """Batch size, epoch budget and patience of the MLP for n training documents.

    updates: the schedule of every reported MLP run. The budget is defined in optimiser
             updates, so that small training sets are not under-trained: batches of
             n // 50 documents (between 16 and 256), at most max(12, ceil(940 / updates
             per epoch)) epochs, early stopping with a patience of three epochs. At the
             reference size this gives batches of 256 and at most 12 epochs.
    epochs:  the control of E1b, a budget fixed in epochs whatever the size: batches of
             256, at most 12 epochs, patience two.
    epochs-nostop: the epoch budget without early stopping (patience 12); the epoch with
             the best validation macro-F1 is still the one that is kept.
    """
    if kind == "updates":
        batch = int(np.clip(n // 50, 16, 256))
        return {"batch": batch, "max_epochs": int(max(12, np.ceil(REF_UPDATES / np.ceil(n / batch)))), "patience": 3}
    if kind == "epochs":
        return {"batch": 256, "max_epochs": 12, "patience": 2}
    if kind == "epochs-nostop":
        return {"batch": 256, "max_epochs": 12, "patience": 12}
    raise ValueError(kind)


def balanced_weights(y):
    """Per-document weights n / (2 n_c), the 'balanced' class weights of scikit-learn."""
    y = np.asarray(y).astype(int)
    cnt = np.bincount(y, minlength=2).astype(float)
    return (len(y) / (2.0 * cnt))[y]


def _analyzer(ngram: int):
    if ngram == 1:
        return lambda toks: toks
    return lambda toks: toks + [a + " " + b for a, b in zip(toks[:-1], toks[1:])]


class Features:
    """Counts and TF-IDF matrices built from token lists (fitted on train only)."""

    def __init__(self, ngram: int = 1):
        self.ngram = ngram
        self.cv = CountVectorizer(analyzer=_analyzer(ngram), max_features=MAX_FEATURES[ngram])
        self.tfidf = TfidfTransformer(sublinear_tf=True)

    def fit(self, docs):
        counts = self.cv.fit_transform(docs)
        self.tfidf.fit(counts)
        return self

    def transform(self, docs):
        counts = self.cv.transform(docs)
        return counts, self.tfidf.transform(counts)


# ----------------------------------------------------------------------------
# Sparse-input MLP
# ----------------------------------------------------------------------------
class SparseMLP(nn.Module):
    def __init__(self, n_in: int, hidden: tuple, dropout: float = 0.2):
        super().__init__()
        self.emb = nn.EmbeddingBag(n_in, hidden[0], mode="sum", sparse=True)
        nn.init.uniform_(self.emb.weight, -0.05, 0.05)
        self.b0 = nn.Parameter(torch.zeros(hidden[0]))
        layers = [nn.ReLU(), nn.Dropout(dropout)]
        for a, b in zip(hidden[:-1], hidden[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        layers += [nn.Linear(hidden[-1], 1)]
        self.head = nn.Sequential(*layers)

    def forward(self, idx, offsets, weights):
        h = self.emb(idx, offsets, per_sample_weights=weights) + self.b0
        return self.head(h).squeeze(-1)


def _batch(x, rows):
    sub = x[rows]
    idx = torch.from_numpy(sub.indices.astype(np.int64))
    offsets = torch.from_numpy(sub.indptr[:-1].astype(np.int64))
    w = torch.from_numpy(sub.data.astype(np.float32))
    return idx, offsets, w


def _scores(model, x, bs=2048):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, x.shape[0], bs):
            out.append(torch.sigmoid(model(*_batch(x, np.arange(s, min(s + bs, x.shape[0]))))).numpy())
    return np.concatenate(out) if out else np.zeros(0)


class MLPClassifierTorch:
    """Binary MLP on sparse TF-IDF rows; early stopping on validation macro-F1."""

    def __init__(self, hidden, seed, lr=2e-3, batch=256, max_epochs=12, patience=2, balanced=False):
        self.hidden, self.seed, self.lr, self.batch = tuple(hidden), seed, lr, batch
        self.max_epochs, self.patience, self.balanced = max_epochs, patience, balanced

    def fit(self, xtr, ytr, xva, yva):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.model = SparseMLP(xtr.shape[1], self.hidden)
        opt_sparse = torch.optim.SparseAdam([self.model.emb.weight], lr=self.lr)
        dense = [p for n, p in self.model.named_parameters() if n != "emb.weight"]
        opt_dense = torch.optim.Adam(dense, lr=self.lr)
        loss_fn = nn.BCEWithLogitsLoss(reduction="none" if self.balanced else "mean")
        wtr = balanced_weights(ytr).astype(np.float32) if self.balanced else None
        ytr = np.asarray(ytr, dtype=np.float32)
        best, best_state, bad, self.epochs, self.updates, self.val_trace = -1.0, None, 0, 0, 0, []
        for ep in range(self.max_epochs):
            self.model.train()
            order = rng.permutation(xtr.shape[0])
            xp, yp = xtr[order], torch.from_numpy(ytr[order])  # one shuffle per epoch
            wp = torch.from_numpy(wtr[order]) if self.balanced else None
            for s in range(0, len(order), self.batch):
                sub = xp[s:s + self.batch]
                idx = torch.from_numpy(sub.indices.astype(np.int64))
                off = torch.from_numpy(sub.indptr[:-1].astype(np.int64))
                w = torch.from_numpy(sub.data.astype(np.float32))
                opt_sparse.zero_grad()
                opt_dense.zero_grad()
                loss = loss_fn(self.model(idx, off, w), yp[s:s + self.batch])
                if self.balanced:
                    loss = (loss * wp[s:s + self.batch]).mean()
                loss.backward()
                opt_sparse.step()
                opt_dense.step()
                self.updates += 1
            f1 = f1_score(yva, (_scores(self.model, xva) >= 0.5).astype(int), average="macro")
            self.epochs = ep + 1
            self.val_trace.append(round(float(f1), 4))
            if f1 > best + 1e-4:
                best, bad = f1, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.model.load_state_dict(best_state)
        self.val_f1 = best
        self.best_epoch = int(np.argmax(self.val_trace)) + 1
        return self

    def predict_proba1(self, x):
        return _scores(self.model, x)


# ----------------------------------------------------------------------------
# Unified fit / score
# ----------------------------------------------------------------------------
def fit_score(name, cfg, seed, ytr, yva, feats=None, emb=None, schedule="updates"):
    """Train `name`; return (predictor, info).

    feats: dict with 'tr_counts','tr_tfidf','va_counts','va_tfidf' for BoW models.
    emb:   dict with 'tr' embedding array for MiniLM-LR.
    The predictor maps a dict like feats/emb for new data to P(y=1). info holds the
    wall-clock and process CPU seconds of the fit and, for the MLP, the batch size, the
    epoch budget, the epochs and optimiser updates that were run and the best epoch.
    """
    t0, c0 = time.time(), time.process_time()
    ytr = np.asarray(ytr)
    bal = bool(cfg.get("balanced", False))
    cw = "balanced" if bal else None
    info = {}
    if name == "Majority":
        p1 = float(ytr.mean() >= 0.5)
        predictor = lambda d: np.full(_n(d), p1)
    elif name == "NB":
        clf = MultinomialNB(alpha=cfg["alpha"], fit_prior=not bal).fit(feats["tr_counts"], ytr)
        predictor = lambda d: clf.predict_proba(d["counts"])[:, 1]
    elif name == "LR":
        clf = LogisticRegression(C=cfg["C"], solver="liblinear", max_iter=1000, class_weight=cw).fit(feats["tr_tfidf"], ytr)
        predictor = lambda d: clf.predict_proba(d["tfidf"])[:, 1]
        info["n_iter"] = int(np.max(clf.n_iter_))
    elif name == "LR-count":
        clf = LogisticRegression(C=cfg["C"], solver="liblinear", max_iter=1000, class_weight=cw).fit(feats["tr_counts"], ytr)
        predictor = lambda d: clf.predict_proba(d["counts"])[:, 1]
        info["n_iter"] = int(np.max(clf.n_iter_))
    elif name == "MLP":
        sch = mlp_schedule(len(ytr), schedule)
        clf = MLPClassifierTorch(cfg["hidden"], seed, balanced=bal, **sch).fit(feats["tr_tfidf"], ytr, feats["va_tfidf"],
                                                                                np.asarray(yva))
        predictor = lambda d: clf.predict_proba1(d["tfidf"])
        info.update({"batch": sch["batch"], "max_epochs": sch["max_epochs"], "patience": sch["patience"],
                     "epochs": clf.epochs, "updates": clf.updates, "best_epoch": clf.best_epoch,
                     "val_f1_first": clf.val_trace[0], "val_f1_best": clf.val_f1})
    elif name == "MiniLM-LR":
        clf = LogisticRegression(C=cfg["C"], max_iter=3000, class_weight=cw).fit(emb["tr"], ytr)
        predictor = lambda d: clf.predict_proba(d["emb"])[:, 1]
        info["n_iter"] = int(np.max(clf.n_iter_))
    else:
        raise ValueError(name)
    info["fit_seconds"] = time.time() - t0
    info["fit_cpu"] = time.process_time() - c0
    return predictor, info


def _n(d):
    for k in ("counts", "tfidf", "emb"):
        if k in d and d[k] is not None:
            return d[k].shape[0]
    raise ValueError("empty data dict")


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def metrics(y, p1, n_bins=15):
    y = np.asarray(y)
    pred = (p1 >= 0.5).astype(int)
    conf = np.where(pred == 1, p1, 1 - p1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return {"accuracy": correct.mean(), "macro_f1": f1_score(y, pred, average="macro"),
            "ece": ece, "brier": float(np.mean((p1 - y) ** 2))}
