"""Hybrid search: keyword scores (BM25) blended with learned vector scores."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .encoder import Encoder
from .parse import Function, parse_repo
from .text import tokenize

# Both chosen on the development repositories. See scripts/evaluate.py.
NAME_WEIGHT = 3
VECTOR_WEIGHT = 0.7


@dataclass(frozen=True)
class Hit:
    function: Function
    score: float

    @property
    def location(self) -> str:
        return f"{self.function.path}:{self.function.start}-{self.function.end}"


def function_tokens(fn: Function, include_doc: bool = True) -> list[str]:
    """Names say the most about a function, so they count several times."""
    tokens = tokenize(fn.name) * NAME_WEIGHT + tokenize(fn.path.removesuffix(".py")) + tokenize(fn.body)
    return tokens + tokenize(fn.doc) if include_doc else tokens


def standardize(scores: np.ndarray) -> np.ndarray:
    return (scores - scores.mean()) / (scores.std() + 1e-9)


class Index:
    def __init__(self, functions: list[Function], encoder: Encoder | None = None, include_doc: bool = True):
        if not functions:
            raise ValueError("no Python functions found")
        self.functions = functions
        self.encoder = encoder or Encoder.load()
        docs = [function_tokens(f, include_doc) for f in functions]
        self.bm25 = BM25(docs)
        self.vectors = self.encoder.encode_code(docs)

    @classmethod
    def from_repo(cls, root: str | Path) -> "Index":
        return cls(list(parse_repo(root)))

    def scores(self, query: str, vector_weight: float = VECTOR_WEIGHT) -> np.ndarray:
        tokens = tokenize(query)
        keyword = standardize(self.bm25.scores(tokens))
        vector = standardize(self.vectors @ self.encoder.encode_queries([tokens])[0])
        return (1 - vector_weight) * keyword + vector_weight * vector

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if not tokenize(query):
            return []
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.functions[i], float(scores[i])) for i in order]
