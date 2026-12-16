"""Tokenisation used consistently by every retrieval stage."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# A short, hand-picked stopword list. Question words are included because
# they appear in almost every query and almost never discriminate between
# chunks. Domain words are deliberately never added here.
STOPWORDS = frozenset(
    """
    a about an and are as at be by can could do does for from has have how i
    if in into is it its may might must of on or our should so than that the
    their then there these they this to under up was we what when where which
    who why will with within would you your
    """.split()
)


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Lowercase word/number tokens, optionally without stopwords."""
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace; used for quote comparison."""
    return " ".join(text.split())
