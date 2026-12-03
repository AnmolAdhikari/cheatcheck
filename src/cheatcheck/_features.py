"""Turn text columns into sparse document-term matrices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ._tokenize import tokenize


@dataclass
class FieldMatrix:
    field: str
    vocab: list[str]  # column j of X is vocab[j]
    X: sparse.csr_matrix  # n_docs x n_terms, 1 if the term occurs in the document
    lengths: np.ndarray  # number of tokens per document
    tokens: list[list[str]]


def _ngrams(tokens: list[str], ngram_range: tuple[int, int]) -> list[str]:
    lo, hi = ngram_range
    out = []
    for n in range(lo, hi + 1):
        if n == 1:
            out.extend(tokens)
        else:
            out.extend(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return out


def build(texts, field: str, *, ngram_range=(1, 1), tokenizer=None) -> FieldMatrix:
    tok = tokenizer or tokenize
    tokens = [list(tok(t)) for t in texts]
    vocab_index: dict[str, int] = {}
    rows, cols = [], []
    for i, toks in enumerate(tokens):
        for term in set(_ngrams(toks, ngram_range)):
            j = vocab_index.setdefault(term, len(vocab_index))
            rows.append(i)
            cols.append(j)
    data = np.ones(len(rows), dtype=np.float64)
    X = sparse.csr_matrix((data, (rows, cols)), shape=(len(tokens), len(vocab_index)))
    vocab = [None] * len(vocab_index)
    for term, j in vocab_index.items():
        vocab[j] = term
    lengths = np.array([len(t) for t in tokens], dtype=np.int64)
    return FieldMatrix(field=field, vocab=vocab, X=X, lengths=lengths, tokens=tokens)
