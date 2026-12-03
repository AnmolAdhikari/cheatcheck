"""A small synthetic NLI-style dataset with planted shortcuts, for trying cheatcheck out."""

from __future__ import annotations

import numpy as np
import pandas as pd

_SUBJECTS = ["a man", "a woman", "two children", "a dog", "an old man", "a girl", "three people", "a boy"]
_ACTIONS = ["is riding a bike", "is playing guitar", "is cooking dinner", "is walking in the park",
            "is reading a book", "is swimming", "is climbing a rock", "is painting a wall"]
_PLACES = ["on a street", "near the river", "in a kitchen", "at the beach", "in a small room", "outside"]
_NEGATIONS = ["nobody", "never", "not"]
_NEUTRAL_EXTRAS = ["for the first time", "because they are bored", "with their best friend", "to win a prize"]


def make_example(n: int = 3000, seed: int = 0, shortcuts: bool = True) -> pd.DataFrame:
    """Premise/hypothesis pairs with labels entailment, neutral, contradiction.

    With ``shortcuts=True`` the hypotheses carry the classic NLI artifacts: negation words mostly in
    contradictions, and extra purpose clauses (longer hypotheses) mostly in neutral pairs. The premise carries
    no information about the label. With ``shortcuts=False`` the same words appear at the same rate in every
    label, so a scan should find nothing.
    """
    rng = np.random.default_rng(seed)
    labels = rng.choice(["entailment", "neutral", "contradiction"], size=n)
    premises, hyps = [], []
    for lab in labels:
        s, a, p = rng.choice(_SUBJECTS), rng.choice(_ACTIONS), rng.choice(_PLACES)
        premises.append(f"{s.capitalize()} {a} {p}.")
        hs, ha = rng.choice(_SUBJECTS), rng.choice(_ACTIONS)
        if shortcuts:
            p_neg = 0.45 if lab == "contradiction" else 0.04
            p_extra = 0.5 if lab == "neutral" else 0.05
        else:
            p_neg, p_extra = 0.18, 0.2
        h = f"{hs} {ha}"
        if rng.random() < p_neg:
            neg = rng.choice(_NEGATIONS)
            h = f"nobody {ha}" if neg == "nobody" else f"{hs} {'is never' if neg == 'never' else 'is not'} {ha[3:]}"
        if rng.random() < p_extra:
            h += " " + rng.choice(_NEUTRAL_EXTRAS)
        hyps.append(h[0].upper() + h[1:] + ".")
    return pd.DataFrame({"premise": premises, "hypothesis": hyps, "label": labels})
