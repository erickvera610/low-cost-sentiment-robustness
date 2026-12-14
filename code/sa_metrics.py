"""Metrics of Paper A. Every number of the article is computed from saved scores P(y = 1) with these functions.

macro_f1, accuracy   at the threshold 0.5 unless a threshold is given; optional document weights
auc                  area under the ROC curve (threshold-free)
ece_top              expected calibration error of the predicted label: 15 equal-width bins of the
                     confidence max(p, 1 - p) over [0.5, 1]
ece_pos              calibration error of the positive-class probability: 15 equal-width bins of p over [0, 1]
brier                mean squared error of p
prior_weights        document weights that give an evaluation set the class proportions of the training data
best_threshold       the threshold that maximises macro-F1 on validation scores
platt                Platt scaling fitted on validation scores (logistic regression on the logit of the score)
adjust_prior         calibrated scores moved from the class prior of the source data to another prior
em_prior             prior-shift correction of Saerens et al. (2002): EM estimate of the class prior of
                     unlabelled data from calibrated scores, and the scores adjusted to that prior
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

N_BINS = 15


def _counts(y, pred, w=None):
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    tp = w[y & pred].sum()
    fp = w[~y & pred].sum()
    fn = w[y & ~pred].sum()
    tn = w[~y & ~pred].sum()
    return tp, fp, fn, tn


def f1_from_counts(tp, fp, fn, tn):
    """Macro-F1 of a binary problem from the four cells (arrays allowed); an empty class or prediction gives F1 = 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        f_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f_neg = np.where(2 * tn + fp + fn > 0, 2 * tn / (2 * tn + fp + fn), 0.0)
    return (f_pos + f_neg) / 2


def macro_f1(y, p1, thr=0.5, w=None):
    return float(f1_from_counts(*_counts(y, np.asarray(p1) >= thr, w)))


def accuracy(y, p1, thr=0.5, w=None):
    tp, fp, fn, tn = _counts(y, np.asarray(p1) >= thr, w)
    return float((tp + tn) / (tp + fp + fn + tn))


def auc(y, p1):
    y = np.asarray(y)
    return float(roc_auc_score(y, p1)) if 0 < y.sum() < len(y) else float("nan")


def ece_top(y, p1, n_bins=N_BINS):
    y, p1 = np.asarray(y), np.asarray(p1, dtype=float)
    pred = (p1 >= 0.5).astype(int)
    conf = np.where(pred == 1, p1, 1 - p1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    out = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def ece_pos(y, p1, n_bins=N_BINS):
    y, p1 = np.asarray(y, dtype=float), np.asarray(p1, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (p1 >= lo) & (p1 <= hi) if i == 0 else (p1 > lo) & (p1 <= hi)
        if m.any():
            out += m.mean() * abs(y[m].mean() - p1[m].mean())
    return float(out)


def reliability(y, p1, n_bins=10):
    """Bins of the positive-class probability: (mean probability, share of positives, share of documents)."""
    y, p1 = np.asarray(y, dtype=float), np.asarray(p1, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (p1 >= lo) & (p1 <= hi) if i == 0 else (p1 > lo) & (p1 <= hi)
        rows.append((float(p1[m].mean()) if m.any() else np.nan, float(y[m].mean()) if m.any() else np.nan, float(m.mean())))
    return rows


def brier(y, p1):
    return float(np.mean((np.asarray(p1, dtype=float) - np.asarray(y)) ** 2))


def prior_weights(y, pi_target):
    """Weights that give the documents the class proportion pi_target of positives."""
    y = np.asarray(y).astype(int)
    pi = y.mean()
    return np.where(y == 1, pi_target / pi, (1 - pi_target) / (1 - pi))


def best_threshold(yva, pva):
    """Threshold with the highest validation macro-F1 among the midpoints of the sorted validation scores
    (ties: the candidate closest to 0.5)."""
    pva = np.asarray(pva, dtype=float)
    u = np.unique(pva)
    cand = np.concatenate([[0.5], (u[:-1] + u[1:]) / 2]) if len(u) > 1 else np.array([0.5])
    if len(cand) > 400:  # a regular subsample of the candidates is enough
        cand = np.concatenate([[0.5], cand[1:][:: len(cand) // 400]])
    f = np.array([macro_f1(yva, pva, t) for t in cand])
    best = np.flatnonzero(f >= f.max() - 1e-12)
    return float(cand[best[np.argmin(np.abs(cand[best] - 0.5))]])


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def platt(yva, pva):
    """Platt scaling: returns a function that maps scores to calibrated probabilities (identity if one class only)."""
    yva = np.asarray(yva)
    if yva.min() == yva.max():
        return lambda p: np.asarray(p, dtype=float)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(pva).reshape(-1, 1), yva)
    return lambda p: lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


def adjust_prior(p, pi_source, pi_target):
    """P(y = 1) under the prior pi_target, from the calibrated probability p under the prior pi_source."""
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    a = pi_target / pi_source * p
    b = (1 - pi_target) / (1 - pi_source) * (1 - p)
    return a / (a + b)


def em_prior(p, pi_source, w=None, n_iter=500, tol=1e-8):
    """EM of Saerens et al. (2002). p: calibrated P(y = 1) under the source prior; w: optional document weights.
    Returns (estimated prior of the evaluation documents, p adjusted to that prior)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    w = None if w is None else np.asarray(w, dtype=float)
    pi = float(pi_source)
    for _ in range(n_iter):
        new = float(np.average(adjust_prior(p, pi_source, pi), weights=w))
        done = abs(new - pi) < tol
        pi = min(max(new, 1e-6), 1 - 1e-6)
        if done:
            break
    return pi, adjust_prior(p, pi_source, pi)


def all_metrics(y, p1):
    y = np.asarray(y)
    return {"n_docs": len(y), "pos_rate": float(y.mean()), "pred_pos": float((np.asarray(p1) >= 0.5).mean()),
            "macro_f1": macro_f1(y, p1), "accuracy": accuracy(y, p1), "auc": auc(y, p1),
            "ece": ece_top(y, p1), "ece_pos": ece_pos(y, p1), "brier": brier(y, p1)}
