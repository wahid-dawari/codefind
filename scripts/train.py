"""Train the dual encoder with a contrastive loss. NumPy only, runs on a CPU."""

import argparse
import time
from collections import Counter

import numpy as np

from codefind.encoder import Encoder, bag, normalize
from codefind.index import function_tokens
from codefind.text import tokenize
from data import DEV, TEST, TRAIN, functions, queries


def load_pairs(names):
    texts, codes = [], []
    for name in names:
        fns = functions(name)
        for text, i in queries(fns):
            texts.append(text)
            codes.append(function_tokens(fns[i], include_doc=False))
    return texts, codes


class Adam:
    def __init__(self, shape, lr):
        self.m, self.v, self.t, self.lr = np.zeros(shape, np.float32), np.zeros(shape, np.float32), 0, lr

    def step(self, param, grad, scale):
        self.t += 1
        self.m += 0.1 * (grad - self.m)
        self.v += 0.001 * (grad * grad - self.v)
        m, v = self.m / (1 - 0.9**self.t), self.v / (1 - 0.999**self.t)
        param -= self.lr * scale * m / (np.sqrt(v) + 1e-8)


def loss_and_grads(qbag, cbag, query, code, temperature):
    """Symmetric InfoNCE: each docstring must pick out its function, and vice versa."""
    qraw, craw = qbag @ query, cbag @ code
    q, c = normalize(qraw), normalize(craw)
    logits = q @ c.T / temperature
    n = len(logits)

    def softmax(x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    rows, cols = softmax(logits), softmax(logits.T).T
    diagonal = np.arange(n)
    loss = -(np.log(rows[diagonal, diagonal] + 1e-12) + np.log(cols[diagonal, diagonal] + 1e-12)).mean() / 2
    dlogits = (rows + cols) / 2
    dlogits[diagonal, diagonal] -= 1
    dlogits /= n * temperature

    def through_normalize(grad, unit, raw):
        grad = grad - (grad * unit).sum(axis=1, keepdims=True) * unit
        return grad / (np.linalg.norm(raw, axis=1, keepdims=True) + 1e-9)

    gq = qbag.T @ through_normalize(dlogits @ c, q, qraw)
    gc = cbag.T @ through_normalize(dlogits.T @ q, c, craw)
    return loss, gq, gc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--vocab", type=int, default=20_000)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--temperature", type=float, default=0.07)
    args = p.parse_args()
    rng = np.random.default_rng(0)

    texts, codes = load_pairs(TRAIN)
    # Some packages copy code from others, so drop any docstring found in dev or test.
    held_out = {text for name in DEV + TEST for text, _ in queries(functions(name))}
    keep = [i for i, t in enumerate(texts) if t not in held_out]
    words, codes = [tokenize(texts[i]) for i in keep], [codes[i] for i in keep]
    print(f"{len(words):,} training pairs ({len(texts) - len(keep)} overlaps removed)", flush=True)

    df = Counter(t for doc in codes for t in set(doc)) + Counter(t for doc in words for t in set(doc))
    terms = [t for t, n in df.most_common(args.vocab) if n >= 3]
    idf = np.log(2 * len(words) / np.array([df[t] for t in terms], dtype=np.float32))
    vocab = {t: i for i, t in enumerate(terms)}
    qbags, cbags = bag(words, vocab, idf), bag(codes, vocab, idf)

    # Both tables start equal, so the model begins as a plain word-overlap matcher.
    query = rng.normal(0, 1 / np.sqrt(args.dim), (len(terms), args.dim)).astype(np.float32)
    code = query.copy()
    opt_q, opt_c = Adam(query.shape, args.lr), Adam(code.shape, args.lr)
    steps = args.epochs * (len(words) // args.batch)
    step, start = 0, time.time()
    for epoch in range(args.epochs):
        order, losses = rng.permutation(len(words)), []
        for b in range(len(words) // args.batch):
            ids = order[b * args.batch : (b + 1) * args.batch]
            loss, gq, gc = loss_and_grads(qbags[ids], cbags[ids], query, code, args.temperature)
            scale = 1 - step / steps
            opt_q.step(query, gq, scale)
            opt_c.step(code, gc, scale)
            losses.append(loss)
            step += 1
        print(f"epoch {epoch + 1:>2}  loss {np.mean(losses):.3f}  {time.time() - start:.0f}s", flush=True)
    Encoder(terms, idf, query, code).save()


if __name__ == "__main__":
    main()
