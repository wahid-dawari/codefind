from collections import Counter

import numpy as np
from scipy import sparse


class BM25:
    """BM25 stored as a sparse term-by-document matrix, so a query is a few row sums."""

    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.vocab: dict[str, int] = {}
        rows, cols, counts = [], [], []
        for col, doc in enumerate(docs):
            for term, n in Counter(doc).items():
                rows.append(self.vocab.setdefault(term, len(self.vocab)))
                cols.append(col)
                counts.append(n)
        rows, cols = np.array(rows, dtype=int), np.array(cols, dtype=int)
        tf = np.array(counts, dtype=np.float32)
        length = np.array([len(d) for d in docs], dtype=np.float32)
        df = np.bincount(rows, minlength=len(self.vocab))
        idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * length / max(length.mean(), 1))
        weights = idf[rows] * tf * (k1 + 1) / (tf + norm[cols])
        self.matrix = sparse.csr_matrix(
            (weights.astype(np.float32), (rows, cols)), shape=(len(self.vocab), len(docs))
        )

    def scores(self, query: list[str]) -> np.ndarray:
        rows = [self.vocab[t] for t in set(query) if t in self.vocab]
        return np.asarray(self.matrix[rows].sum(axis=0)).ravel()
