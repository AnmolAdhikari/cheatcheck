"""Unicode-safe word tokenizer.

Python's ``\\w`` does not match combining marks, so ``re.findall(r"\\w+", "नेपाली")`` breaks the word into
pieces ("न", "प", "ल"). The same happens in Hindi, Bengali, Tamil, Thai, Arabic with vowel marks, and
accented text in decomposed form. Zero-width joiners (U+200C, U+200D), which Nepali and other scripts
use to shape conjuncts such as "पर्‍यो", stay inside the word too.

Here a word is a run of letters, digits *and* combining marks, and every other non-space character
(punctuation, emoji, symbols) is its own token, because "!" or "?" can be a giveaway too.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from functools import lru_cache


@lru_cache(maxsize=1)
def _mark_class() -> str:
    """Character-class ranges for every combining mark (Unicode categories Mn, Mc, Me)."""
    parts = []
    start = prev = None
    for cp in range(sys.maxunicode + 1):
        if unicodedata.category(chr(cp))[0] == "M":
            if start is None:
                start = cp
            elif cp != prev + 1:
                parts.append((start, prev))
                start = cp
            prev = cp
    if start is not None:
        parts.append((start, prev))
    return "".join(f"\\U{a:08x}" if a == b else f"\\U{a:08x}-\\U{b:08x}" for a, b in parts)


@lru_cache(maxsize=1)
def _pattern() -> re.Pattern:
    marks = _mark_class() + "\u200c\u200d"  # zero-width (non-)joiners shape conjuncts inside words, e.g. "पर्‍यो"
    w = f"[\\w{marks}]+"
    word = f"{w}(?:['\u2019]{w})*"  # keep apostrophes inside words: don't, n't, rock'n'roll
    other = f"[^\\s\\w{marks}]"
    return re.compile(f"{word}|{other}")


def tokenize(text) -> list[str]:
    """Split text into lower-cased word and punctuation tokens, keeping combining marks inside words.

    >>> tokenize("Nobody is sleeping!")
    ['nobody', 'is', 'sleeping', '!']
    >>> tokenize("They don't know")
    ['they', "don't", 'know']
    >>> tokenize("मलाई नेपाली मन पर्छ।")
    ['मलाई', 'नेपाली', 'मन', 'पर्छ', '।']
    """
    if text is None or (isinstance(text, float) and text != text):
        return []
    text = unicodedata.normalize("NFC", str(text)).casefold()
    return _pattern().findall(text)
