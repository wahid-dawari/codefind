# codefind

Search Python code by describing what it does. codefind returns the matching functions with their file and line numbers.

![Search page](docs/search.png)

It combines keyword search with a small neural model trained from scratch in NumPy. It runs locally on a CPU and needs no API key.

## Results

The test uses 3,085 queries over 10,587 functions from 10 packages that were never used for training or tuning.

| Method | Top-1 | Top-5 | Top-10 | MRR |
| --- | --- | --- | --- | --- |
| BM25, whole words | 15.6% | 32.8% | 40.4% | 0.240 |
| BM25, split identifiers | 35.9% | 64.8% | 74.0% | 0.489 |
| Learned vectors only | 35.0% | 61.5% | 70.8% | 0.472 |
| **Hybrid** | **43.4%** | **70.8%** | **78.7%** | **0.558** |

Most of the gain comes from splitting names such as `getHTTPUrl` into words and giving function names more weight. The learned vectors add another 6 points of top-5 accuracy.

On 2 CPU cores, indexing 3,080 parsed functions takes 0.18 s and a typical query takes 0.4 ms.

**How it is tested:** each query is the first sentence of a function's docstring, and the correct result is that function. Docstrings are removed from the index first, so a query can't match its own text. Real searches are often vaguer than docstrings, so expect different accuracy in practice.

## Run it

```sh
pip install -e .
python -m codefind search path/to/repo "check if a host should skip the proxy"
python -m codefind serve path/to/repo   # http://localhost:8001
```

## How it works

1. **Parse:** Python's `ast` module extracts every function with its name, docstring and line numbers.
2. **Tokenize:** names are split into words, so `should_bypass_proxies` matches "bypass proxy".
3. **Keyword score:** BM25 is stored as a sparse matrix, so a query only sums a few rows.
4. **Vector score:** a dual encoder maps English and code into the same 128-dimensional space.
5. **Blend:** both scores are standardized, then mixed 30% keyword and 70% vector. That ratio was chosen on 6 separate development packages.

## Training

The encoder learns from 105,921 docstring and function pairs taken from 82 open-source packages. Its contrastive loss pulls each docstring toward its own function and away from the 1,023 others in the batch. The gradients are written by hand and checked against finite differences in the tests. Training takes about 75 seconds on 2 cores, after the data is loaded.

```sh
pip install -e ".[dev]"
PYTHONPATH=. python scripts/train.py           # downloads about 600 MB of packages
PYTHONPATH=. python scripts/evaluate.py --dev  # choose the blend
PYTHONPATH=. python scripts/evaluate.py        # final test
pytest
```

Packages are downloaded at their latest versions, so retraining later will give slightly different numbers.

## Limits

- It only supports Python.
- The model ignores word order, so "convert A to B" and "convert B to A" look the same.
- It finds code but does not explain it or write answers.
