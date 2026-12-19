"""Turn code and English into the same kind of tokens."""

import re

_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_STOP = frozenset(
    "a an and are as at be by for from if in into is it its of on or that the this to "
    "was were will with which when whether how do does i we you can should where what "
    "self cls def".split()
)


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Split on punctuation, snake_case and camelCase: `getHTTPUrls` -> get, http, url."""
    words = (_singular(w.lower()) for w in _WORD.findall(text))
    return [w for w in words if w not in _STOP and len(w) > 1]
