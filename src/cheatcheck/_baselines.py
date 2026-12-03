"""Deliberately simple classifiers that look at only part of the data.

If a model that never reads the premise, or that only knows how long the text is, beats guessing by a wide
margin, the dataset has a shortcut. All scores are out-of-fold (stratified k-fold), so nothing is evaluated on
the rows it was trained on.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def stratified_folds(y: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=np.int64)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def _nb_fit_predict(X_tr, y_tr, X_te, n_classes: int, alpha: float = 1.0) -> np.ndarray:
    """Multinomial naive Bayes on binary term-presence features (sparse)."""
    Y = sparse.csr_matrix((np.ones(len(y_tr)), (np.arange(len(y_tr)), y_tr)), shape=(len(y_tr), n_classes))
    counts = np.asarray((Y.T @ X_tr).todense()) + alpha  # classes x terms
    log_prob = np.log(counts) - np.log(counts.sum(axis=1, keepdims=True))
    prior = np.log(np.bincount(y_tr, minlength=n_classes) + 1.0)
    scores = X_te @ log_prob.T + prior
    return np.asarray(scores).argmax(axis=1)


def _length_features(lengths: np.ndarray, train_mask: np.ndarray, n_bins: int = 10) -> sparse.csr_matrix:
    """One-hot quantile bins of a length column, with bin edges learned on the training rows only."""
    edges = np.unique(np.quantile(lengths[train_mask], np.linspace(0, 1, n_bins + 1)[1:-1]))
    b = np.searchsorted(edges, lengths, side="right")
    return sparse.csr_matrix((np.ones(len(b)), (np.arange(len(b)), b)), shape=(len(b), len(edges) + 1))


def cross_val_predict(view, y: np.ndarray, folds: np.ndarray, n_classes: int) -> np.ndarray:
    """``view`` is either a sparse matrix (bag of words) or a list of length arrays (length only)."""
    pred = np.empty(len(y), dtype=np.int64)
    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        if isinstance(view, list):  # lengths of one or more fields
            X = sparse.hstack([_length_features(lens, tr) for lens in view]).tocsr()
        else:
            X = view
        pred[te] = _nb_fit_predict(X[tr], y[tr], X[te], n_classes)
    return pred


def majority_predict(y: np.ndarray, folds: np.ndarray, n_classes: int) -> np.ndarray:
    pred = np.empty(len(y), dtype=np.int64)
    for f in np.unique(folds):
        te = folds == f
        pred[te] = np.bincount(y[~te], minlength=n_classes).argmax()
    return pred
