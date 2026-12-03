"""Lossless text normalisation used both for validation and for scoring.

Only representation is normalised (whitespace, unicode look-alike punctuation).
Character *identity* is never changed: no O->0, l->1 style "corrections", because
those are guesses and the project rule is that guesses are never substituted
silently for recognition results.
"""
from __future__ import annotations

import re
import unicodedata

from ..layout import NUMERIC_KINDS

_PUNCT_MAP = {
    "−": "-", "–": "-", "—": "-",  # minus / dashes
    "，": ",", "．": ".", "：": ":", "％": "%",  # full-width forms
    " ": " ",
}


def normalize(text: str | None, kind: str = "text") -> str:
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = "".join(_PUNCT_MAP.get(ch, ch) for ch in t)
    if kind in NUMERIC_KINDS:
        t = re.sub(r"\s+", "", t)
    else:
        t = re.sub(r"\s+", " ", t).strip()
    return t
