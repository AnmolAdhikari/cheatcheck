"""The main entry point: ``cheatcheck.scan``."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from . import _baselines as bl
from ._features import FieldMatrix, build
from ._stats import bh_qvalues, binom_upper_p, holm, macro_f1, wilson


@dataclass
class Report:
    """Result of :func:`scan`. Print it, or use ``.words``, ``.baselines``, ``.examples()`` and ``.plot()``."""

    n: int
    fields: list[str]
    labels: list
    label_rates: np.ndarray
    words: pd.DataFrame
    baselines: pd.DataFrame
    all_words: pd.DataFrame
    alpha: float
    min_lift: float
    min_count: int
    _data: pd.DataFrame = field(repr=False, default=None)
    _matrices: dict = field(repr=False, default_factory=dict)
    _label_col: str = field(repr=False, default="label")

    # ------------------------------------------------------------------ text
    def summary(self, max_words: int = 10) -> str:
        lines = []
        nf = len(self.fields)
        lines.append(
            f"cheatcheck: {self.n:,} examples, {len(self.labels)} labels, "
            f"{nf} text field{'s' if nf > 1 else ''} ({', '.join(self.fields)})"
        )
        rates = ", ".join(f"{lab} {r:.1%}" for lab, r in zip(self.labels, self.label_rates, strict=True))
        lines.append(f"labels: {rates}")
        b = self.baselines
        guess = b.loc[b.baseline == "guess the most common label"].iloc[0]
        lines.append("")
        lines.append("Shortcuts (5-fold cross-validated naive Bayes, 95% CI):")
        for _, r in b.iterrows():
            if r.baseline == "guess the most common label":
                continue
            ci = f"({r.ci_low:.1%} to {r.ci_high:.1%})"
            gain = (r.accuracy - guess.accuracy) * 100
            if r.reference:
                tag = "          "
                text = f"{r.baseline} (reference): {r.accuracy:.1%} {ci}"
            elif r.shortcut:
                tag = "[SHORTCUT]"
                text = f"{r.baseline}: {r.accuracy:.1%} {ci}, {gain:+.1f} points over guessing"
                if pd.notna(r.share_of_full) and nf > 1:
                    if r.share_of_full >= 0.95:
                        text += " (as good as using every field)"
                    else:
                        text += f" ({r.share_of_full:.0%} of the gain from using every field)"
            else:
                tag = "[OK]      "
                text = f"{r.baseline}: {r.accuracy:.1%} {ci}, no real gain over guessing"
            lines.append(f"{tag} {text}")
        lines.append(f"           guessing the most common label: {guess.accuracy:.1%}")
        lines.append("")
        w = self.words
        lines.append(
            f"Giveaway words (false discovery rate {self.alpha:g}, at least {self.min_lift:g}x the base rate, "
            f"seen in at least {self.min_count} examples):"
        )
        if w.empty:
            lines.append("[OK]       none found")
        else:
            leaders = w[w.appears_with.map(lambda v: isinstance(v, list))]
            for _, r in leaders.head(max_words).iterrows():
                where = f"{r.field} " if nf > 1 else ""
                term = self._phrase(r.field, [r.term, *r.appears_with]) if r.appears_with else r.term
                lines.append(
                    f"[GIVEAWAY] {where}{term!r}: {int(r.n):,} examples, {r.p_label:.0%} {r.label} "
                    f"(base rate {r.base_rate:.0%})"
                )
            if len(leaders) > max_words:
                lines.append(f"           ... and {len(leaders) - max_words} more, see report.words")
        lines.append("")
        lines.append("Verdict: " + self.verdict())
        return "\n".join(lines)

    def verdict(self) -> str:
        b = self.baselines
        sc = b[b.shortcut & ~b.reference]
        guess = b.loc[b.baseline == "guess the most common label", "accuracy"].iloc[0]
        if sc.empty and self.words.empty:
            return "no shortcut found; the simple baselines do no better than guessing."
        if not sc.empty:
            top = sc.sort_values("accuracy", ascending=False).iloc[0]
            part = top["baseline"].replace(" alone", "")
            return (
                f"a model can score {top['accuracy']:.1%} on this data using only the {part} "
                f"(guessing gives {guess:.1%}). Check that your model is not just learning this shortcut."
            )
        n_leaders = int(self.words.appears_with.map(lambda v: isinstance(v, list)).sum())
        return (
            f"{n_leaders} words or phrases are tied to a label far more than chance allows, but the simple "
            "partial-input baselines do not beat guessing by much. Inspect the words before trusting the labels."
        )

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        import html

        return f"<pre>{html.escape(self.summary())}</pre>"

    # -------------------------------------------------------------- helpers
    def _phrase(self, field: str, terms: list[str]) -> str:
        """Put words that always occur together in the order they appear in the first example containing all."""
        m: FieldMatrix = self._matrices[field]
        want = set(terms)
        for toks in m.tokens:
            if want.issubset(toks):
                seen, ordered = set(), []
                for t in toks:
                    if t in want and t not in seen:
                        ordered.append(t)
                        seen.add(t)
                return " ".join(ordered)
        return " / ".join(terms)

    def examples(self, term: str, field: str | None = None, n: int = 5, label=None) -> pd.DataFrame:
        """Rows whose ``field`` contains ``term`` (optionally only rows with a given label)."""
        field = field or self.fields[0]
        m: FieldMatrix = self._matrices[field]
        term = term.casefold()
        try:
            j = m.vocab.index(term)
        except ValueError as err:
            raise KeyError(f"{term!r} does not occur in {field!r}") from err
        rows = m.X[:, j].nonzero()[0]
        out = self._data.iloc[rows]
        if label is not None:
            out = out[out[self._label_col] == label]
        return out.head(n)

    def to_frame(self) -> pd.DataFrame:
        return self.words.copy()

    def plot(self, ax=None, top: int = 8):
        from ._plot import plot_report

        return plot_report(self, ax=ax, top=top)


def _group_cooccurring(words: pd.DataFrame, mats: dict, threshold: float = 0.8) -> list:
    """For each flagged word, the later flagged words (same field and label) that occur in almost exactly the
    same examples (Jaccard >= threshold). Those are parts of one phrase, e.g. "because they are bored".
    The leader keeps a list of its companions; companions get the leader's name as a string."""
    out: list = [[] for _ in range(len(words))]
    taken: dict[int, str] = {}
    for (f, _lab), idx in words.groupby(["field", "label"]).groups.items():
        idx = sorted(idx)
        m = mats[f]
        pos = {t: j for j, t in enumerate(m.vocab)}
        cols = m.X[:, [pos[t] for t in words.loc[idx, "term"]]].tocsc()
        sizes = np.asarray(cols.sum(axis=0)).ravel()
        inter = (cols.T @ cols).toarray()
        for a, ia in enumerate(idx):
            if ia in taken:
                continue
            for b in range(a + 1, len(idx)):
                ib = idx[b]
                if ib in taken:
                    continue
                jac = inter[a, b] / (sizes[a] + sizes[b] - inter[a, b])
                if jac >= threshold:
                    out[ia].append(words.at[ib, "term"])
                    taken[ib] = words.at[ia, "term"]
    for i, leader in taken.items():
        out[i] = leader
    return out


def _as_frame(data) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data
    if hasattr(data, "to_pandas"):  # Hugging Face Dataset, polars, pyarrow
        return data.to_pandas()
    return pd.DataFrame(data)


def scan(
    data,
    text,
    label: str = "label",
    *,
    ngram_range: tuple[int, int] = (1, 1),
    min_count: int = 20,
    alpha: float = 0.01,
    min_lift: float = 1.5,
    min_gain: float = 0.03,
    folds: int = 5,
    random_state: int = 0,
    tokenizer=None,
    drop_labels=None,
) -> Report:
    """Check whether a labelled text dataset can be solved without really reading it.

    Parameters
    ----------
    data : DataFrame, dict of lists, or anything with ``.to_pandas()`` (e.g. a Hugging Face Dataset).
    text : name of the text column, or a list of columns for multi-part inputs
        (e.g. ``["premise", "hypothesis"]`` or ``["question", "answer"]``). Each part is also tested on its own.
    label : name of the label column.
    ngram_range : (1, 1) for single words, (1, 2) to also test two-word phrases.
    min_count : only test words that occur in at least this many examples.
    alpha : false discovery rate for giveaway words, and significance level for shortcuts.
    min_lift : a giveaway word must raise the chance of its label to at least this multiple of the base rate.
    min_gain : a shortcut must beat guessing by at least this much accuracy (0.03 = 3 points).
    folds : number of cross-validation folds for the baselines.
    tokenizer : optional function ``str -> list[str]``; the default keeps Devanagari and other scripts intact.
    drop_labels : labels to ignore, e.g. ``[-1]`` for unlabelled SNLI rows.
    """
    df = _as_frame(data)
    fields = [text] if isinstance(text, str) else list(text)
    missing = [c for c in [*fields, label] if c not in df.columns]
    if missing:
        raise KeyError(f"columns not found: {missing}")
    df = df[df[label].notna()]
    if drop_labels is not None:
        df = df[~df[label].isin(list(drop_labels))]
    df = df.reset_index(drop=True)
    if len(df) < 2 * folds:
        raise ValueError("too few labelled rows to scan")

    labels, y = np.unique(df[label].to_numpy(), return_inverse=True)
    y = y.astype(np.int64)
    k = len(labels)
    if k < 2:
        raise ValueError("need at least two labels")
    rates = np.bincount(y, minlength=k) / len(y)

    mats = {f: build(df[f].tolist(), f, ngram_range=ngram_range, tokenizer=tokenizer) for f in fields}

    # ---------------------------------------------------------------- words
    Y = sparse.csr_matrix((np.ones(len(y)), (np.arange(len(y)), y)), shape=(len(y), k))
    rows = []
    for f, m in mats.items():
        n_t = np.asarray(m.X.sum(axis=0)).ravel()
        keep = np.flatnonzero(n_t >= min_count)
        if keep.size == 0:
            continue
        co = np.asarray((m.X[:, keep].T @ Y).todense())  # terms x labels
        n = n_t[keep][:, None].repeat(k, axis=1)
        p0 = np.broadcast_to(rates, co.shape)
        p_hat = co / n
        z = (p_hat - p0) / np.sqrt(p0 * (1 - p0) / n)
        pval = binom_upper_p(co, n, p0)
        for a, j in enumerate(keep):
            for c in range(k):
                rows.append((f, m.vocab[j], labels[c], int(n[a, c]), int(co[a, c]), p_hat[a, c], rates[c], z[a, c],
                             pval[a, c]))
    cols = ["field", "term", "label", "n", "n_label", "p_label", "base_rate", "z", "p"]
    allw = pd.DataFrame(rows, columns=cols)
    if allw.empty:
        allw["q"] = []
        allw["lift"] = []
    else:
        allw["q"] = bh_qvalues(allw["p"].to_numpy())
        allw["lift"] = allw["p_label"] / allw["base_rate"]
    flagged = allw[(allw["q"] <= alpha) & (allw["lift"] >= min_lift)]
    words = flagged.sort_values(["z"], ascending=False).reset_index(drop=True)
    words["appears_with"] = _group_cooccurring(words, mats)

    # ------------------------------------------------------------ baselines
    fold_id = bl.stratified_folds(y, folds, random_state)
    views = []
    guess = bl.majority_predict(y, fold_id, k)
    views.append(("guess the most common label", guess, False))
    all_X = sparse.hstack([m.X for m in mats.values()]).tocsr()
    full_pred = bl.cross_val_predict(all_X, y, fold_id, k)
    full_name = "all fields, bag of words" if len(fields) > 1 else f"{fields[0]}, bag of words"
    if len(fields) > 1:
        for f, m in mats.items():
            views.append((f"{f} alone", bl.cross_val_predict(m.X, y, fold_id, k), False))
    views.append(("length alone", bl.cross_val_predict([m.lengths for m in mats.values()], y, fold_id, k), False))
    first_words = {f: build([" ".join(t[:3]) for t in m.tokens], f, tokenizer=str.split) for f, m in mats.items()}
    fw_X = sparse.hstack([fm.X for fm in first_words.values()]).tocsr()
    views.append(("first three words alone", bl.cross_val_predict(fw_X, y, fold_id, k), False))
    views.append((full_name, full_pred, True))

    acc_guess = float(np.mean(guess == y))
    acc_full = float(np.mean(full_pred == y))
    brow = []
    for name, pred, is_ref in views:
        correct = int(np.sum(pred == y))
        acc = correct / len(y)
        lo, hi = wilson(correct, len(y))
        p = float(binom_upper_p(correct, len(y), acc_guess)) if name != "guess the most common label" else 1.0
        share = (acc - acc_guess) / (acc_full - acc_guess) if acc_full - acc_guess > 0.01 else np.nan
        brow.append(dict(baseline=name, accuracy=acc, ci_low=lo, ci_high=hi, macro_f1=macro_f1(y, pred, k), p=p,
                         share_of_full=share, reference=is_ref))
    b = pd.DataFrame(brow)
    test_rows = ~b.reference & (b.baseline != "guess the most common label")
    b["p_adj"] = np.nan
    b.loc[test_rows, "p_adj"] = holm(b.loc[test_rows, "p"].to_numpy())
    b["shortcut"] = test_rows & (b["p_adj"] <= alpha) & (b["accuracy"] - acc_guess >= min_gain)
    b.loc[~test_rows | b.reference, "share_of_full"] = np.where(b.loc[~test_rows | b.reference, "reference"], 1.0,
                                                               np.nan)

    return Report(n=len(df), fields=fields, labels=list(labels), label_rates=rates, words=words, baselines=b,
                  all_words=allw, alpha=alpha, min_lift=min_lift, min_count=min_count, _data=df, _matrices=mats,
                  _label_col=label)
