"""Dual encoder: maps English and code into one vector space.

Each side has its own embedding table. A text's vector is the normalized,
weighted sum of its token embeddings. It is trained so that a docstring lands
near its own function and far from the other functions in the batch.
"""

from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

DEFAULT_MODEL = Path(__file__).with_name("model.npz")


def bag(docs: list[list[str]], vocab: dict[str, int], idf: np.ndarray) -> sparse.csr_matrix:
    """Rows are documents; values are log-scaled counts times idf, L2-normalized."""
    indptr, indices, data = [0], [], []
    for doc in docs:
        counts = Counter(vocab[t] for t in doc if t in vocab)
        ids = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
        tf = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
        w = (1 + np.log(tf)) * idf[ids]
        indices.append(ids)
        data.append(w / (np.linalg.norm(w) + 1e-9))
        indptr.append(indptr[-1] + len(ids))
    if not docs:
        return sparse.csr_matrix((0, len(vocab)), dtype=np.float32)
    return sparse.csr_matrix(
        (np.concatenate(data), np.concatenate(indices), indptr),
        shape=(len(docs), len(vocab)), dtype=np.float32,
    )


def normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


class Encoder:
    def __init__(self, vocab: list[str], idf: np.ndarray, query: np.ndarray, code: np.ndarray):
        self.terms = vocab
        self.vocab = {t: i for i, t in enumerate(vocab)}
        self.idf, self.query, self.code = idf, query, code

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL) -> "Encoder":
        with np.load(path) as f:
            return cls(f["vocab"].tolist(), f["idf"].astype(np.float32),
                       f["query"].astype(np.float32), f["code"].astype(np.float32))

    def save(self, path: str | Path = DEFAULT_MODEL) -> None:
        np.savez_compressed(path, vocab=np.array(self.terms), idf=self.idf.astype(np.float16),
                            query=self.query.astype(np.float16), code=self.code.astype(np.float16))

    def encode_queries(self, docs: list[list[str]]) -> np.ndarray:
        return normalize(bag(docs, self.vocab, self.idf) @ self.query)

    def encode_code(self, docs: list[list[str]]) -> np.ndarray:
        return normalize(bag(docs, self.vocab, self.idf) @ self.code)
