"""Can each method find a function from its docstring's first sentence?

Docstrings are removed from the indexed code first, so a query never matches
its own text. Ties count against the method.
"""

import re
import sys
import time

import numpy as np

from codefind.bm25 import BM25
from codefind.encoder import Encoder
from codefind.index import VECTOR_WEIGHT, Index
from data import DEV, TEST, functions, queries


def plain_words(text: str) -> list[str]:
    """Baseline tokenizer: whole identifiers, like an ordinary text search."""
    return re.findall(r"\w+", text.lower())


def evaluate(name: str, encoder: Encoder, weights: list[float]) -> tuple[int, dict[str, np.ndarray]]:
    fns = functions(name)
    index = Index(fns, encoder, include_doc=False)
    baseline = BM25([plain_words(f"{f.name} {f.path} {f.body}") for f in fns])
    ranks: dict[str, list[int]] = {}
    for text, target in queries(fns):
        methods = {"plain": baseline.scores(plain_words(text))}
        methods |= {f"{w:.1f}": index.scores(text, w) for w in weights}
        for method, s in methods.items():
            ranks.setdefault(method, []).append(int((s >= s[target]).sum()))
    return len(fns), {m: np.array(r) for m, r in ranks.items()}


def row(label, r):
    print(f"{label:<28}{(r <= 1).mean():>8.1%}{(r <= 5).mean():>8.1%}{(r <= 10).mean():>8.1%}{(1 / r).mean():>8.3f}")


def main():
    encoder = Encoder.load()
    tuning = "--dev" in sys.argv
    weights = [i / 10 for i in range(11)] if tuning else [0.0, VECTOR_WEIGHT, 1.0]
    results, total = [], 0
    for name in DEV if tuning else TEST:
        size, ranks = evaluate(name, encoder, weights)
        total += size
        results.append(ranks)
        if not tuning:
            print(f"{name:<12}{size:>6} functions{len(ranks['plain']):>6} queries   top-5: "
                  f"plain {(ranks['plain'] <= 5).mean():.1%}, "
                  f"hybrid {(ranks[f'{VECTOR_WEIGHT:.1f}'] <= 5).mean():.1%}")
    merged = {m: np.concatenate([r[m] for r in results]) for m in results[0]}
    print(f"\n{len(merged['plain']):,} queries over {total:,} functions in {len(results)} repositories")
    print(f"{'':<28}{'top-1':>8}{'top-5':>8}{'top-10':>8}{'MRR':>8}")
    names = {"plain": "BM25, whole words", "0.0": "BM25, split identifiers", "1.0": "Learned vectors",
             f"{VECTOR_WEIGHT:.1f}": "Hybrid"}
    for method, r in merged.items():
        row(method if tuning else names[method], r)
    if not tuning:
        fns = max((functions(n) for n in TEST), key=len)
        start = time.perf_counter()
        index = Index(fns, encoder)
        built = time.perf_counter() - start
        times = []
        for text, _ in queries(fns)[:500]:
            start = time.perf_counter()
            index.search(text)
            times.append((time.perf_counter() - start) * 1000)
        print(f"\n{len(fns):,} functions: indexed in {built:.2f} s, "
              f"median query {np.median(times):.1f} ms, p99 {np.percentile(times, 99):.1f} ms")


if __name__ == "__main__":
    main()
