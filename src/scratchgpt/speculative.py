"""Speculative decoding (Leviathan et al. 2023; Chen et al. 2023).

A small draft model proposes k tokens one at a time; the target scores all of them in one pass.
Draft token x, proposed with draft probability q(x) where the target gives p(x), is kept with
probability min(1, p(x) / q(x)). At the first rejection the token is resampled from max(0, p - q),
normalised, and the rest of the proposals are dropped. If all k are kept, the target's pass
already gives the distribution of one more token. Every token then has exactly the target's
distribution, while the target runs once per round instead of once per token. With temperature
0 both models are greedy and the output is exactly the target's greedy output.
"""
from types import SimpleNamespace

import numpy as np

from .nn import KVCache
from .tensor import Tensor, no_grad


class NGramDraft:
    """A draft with no network: counts of which token followed each context of up to order - 1
    tokens in a training text, like the datastore drafts of REST (He et al. 2023). It reads the
    longest context it has seen and gives (count + alpha) / (total + alpha * V). Any distribution
    keeps speculative decoding exact, and a dictionary lookup costs next to nothing per token.

    Called like a GPT, draft(idx, cache=cache), it returns log-probabilities for every position of
    idx (one row). The cache only keeps the tokens fed so far, so truncate() works as for a GPT."""

    def __init__(self, ids, vocab_size: int, order: int = 4, alpha: float = 0.1, block_size: int = 10 ** 9):
        self.config = SimpleNamespace(vocab_size=vocab_size, block_size=block_size)
        self.order, self.alpha, self.V = order, alpha, vocab_size
        ids = np.asarray(ids, dtype=np.int64)
        self.tables = []  # per context length n: {context code: dense counts of the next token}
        for n in range(order):
            code = np.zeros(len(ids) - n, dtype=np.int64)
            for j in range(n):  # code of ids[i - n:i] in base V, for every i >= n
                code = code * vocab_size + ids[j:len(ids) - n + j]
            keys, counts = np.unique(code * vocab_size + ids[n:], return_counts=True)
            table = {}
            for key, count in zip(keys.tolist(), counts.tolist()):
                ctx, nxt = divmod(key, vocab_size)
                table.setdefault(ctx, np.zeros(vocab_size))[nxt] = count
            self.tables.append(table)

    def log_probs(self, history: list) -> np.ndarray:
        for n in range(min(self.order - 1, len(history)), -1, -1):
            code = 0
            for t in history[len(history) - n:]:
                code = code * self.V + t
            counts = self.tables[n].get(code)
            if counts is not None:
                return np.log((counts + self.alpha) / (counts.sum() + self.alpha * self.V))
        return np.full(self.V, -np.log(self.V))  # an empty training text

    def __call__(self, idx, cache=None):
        idx = np.asarray(idx)
        if idx.shape[0] != 1:
            raise ValueError("the n-gram draft reads one sequence at a time")
        history = list(cache.tokens[:cache.length]) if cache is not None and cache.length else []
        rows = []
        for t in idx[0].tolist():
            history.append(t)
            rows.append(self.log_probs(history))
        if cache is not None:
            cache.tokens, cache.length = history, len(history)
        return Tensor(np.array(rows)[None]), None


def probabilities(logits, temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def acceptance(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The chance of keeping each token when the draft proposed it: min(1, p / q)."""
    return np.minimum(1.0, p / np.maximum(q, 1e-300))


def residual(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Where a rejected token is resampled from: max(0, p - q), normalised."""
    r = np.maximum(p - q, 0)
    total = r.sum()
    return r / total if total > 0 else p  # p == q: nothing is ever rejected, so this is unused


def feed(model, cache: KVCache, seq: list) -> np.ndarray:
    """Feed the tokens of seq the cache hasn't seen; return their logits (n, vocab)."""
    logits, _ = model(np.array([seq[cache.length:]]), cache=cache)
    return logits.data[0]


def generate(target, draft, idx, max_new_tokens: int, k: int = 4, temperature: float = 1.0, rng=None):
    """Append max_new_tokens tokens to the single prompt idx (1, T). Returns the tokens (1, T + n)
    and counts: target_calls, draft_calls, proposed and accepted draft tokens."""
    idx = np.asarray(idx)
    if idx.ndim != 2 or idx.shape[0] != 1 or idx.shape[1] == 0:
        raise ValueError("speculative decoding takes one prompt of at least one token, shape (1, T)")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if temperature < 0:
        raise ValueError("temperature must be 0 (greedy) or positive")
    if target.config.vocab_size != draft.config.vocab_size:
        raise ValueError("the draft and the target must share a vocabulary")
    block = min(target.config.block_size, draft.config.block_size)
    if idx.shape[1] + max_new_tokens > block:
        raise ValueError(f"{idx.shape[1]} + {max_new_tokens} tokens don't fit a context of {block}")
    rng = rng or np.random.default_rng()
    greedy = temperature == 0
    seq = idx[0].tolist()
    end = len(seq) + max_new_tokens
    tcache, dcache = KVCache(), KVCache()
    stats = {"target_calls": 0, "draft_calls": 0, "proposed": 0, "accepted": 0}

    def pick(probs):
        return int(np.argmax(probs)) if greedy else int(rng.choice(len(probs), p=probs))

    with no_grad():
        while len(seq) < end:
            # the cache can't hold the last token yet: its logits are what each model reads next
            for cache in (tcache, dcache):
                cache.truncate(min(cache.length, len(seq) - 1))
            n = min(k, end - len(seq) - 1)  # drafts beyond the request would be thrown away
            drafts, qs = [], []
            for _ in range(n):
                logits = feed(draft, dcache, seq + drafts)[-1]
                q = probabilities(logits, temperature or 1.0)
                drafts.append(pick(q))
                qs.append(q)
                stats["draft_calls"] += 1
            ps = probabilities(feed(target, tcache, seq + drafts), temperature or 1.0)[-(n + 1):]
            stats["target_calls"] += 1
            stats["proposed"] += n
            kept = 0
            for p, q, x in zip(ps, qs, drafts):
                keep = (np.argmax(p) == x) if greedy else rng.random() < acceptance(p, q)[x]
                if not keep:
                    break
                kept += 1
            if kept < n:
                p, q = ps[kept], qs[kept]
                nxt = int(np.argmax(p)) if greedy else int(rng.choice(len(p), p=residual(p, q)))
            else:
                nxt = pick(ps[n])
            stats["accepted"] += kept
            seq += drafts[:kept] + [nxt]
    return np.array([seq[:end]]), stats
