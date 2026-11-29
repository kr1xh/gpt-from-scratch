"""Grokking on modular addition (Power et al. 2022): a small transformer trained on part of the
table of a + b mod p first memorises its training pairs, and only much later, under weight decay,
gets the rest of the table right too.

The model reads the three tokens "a b =" (the "=" token is p) and predicts the sum at the "="
position. Training is full batch: every step sees every training pair.
"""
import numpy as np

from . import functional as F
from .nn import GPT, GPTConfig
from .tensor import no_grad
from .train import make_optimizers


def modular_addition(p: int, frac: float, seed: int = 0) -> dict:
    """Every pair (a, b) with a, b < p, split at random into a training part of round(frac * p^2)
    pairs and a test part with the rest."""
    a, b = np.divmod(np.arange(p * p), p)
    x = np.stack([a, b, np.full_like(a, p)], axis=1)
    y = (a + b) % p
    order = np.random.default_rng(seed).permutation(p * p)
    train, test = order[:round(frac * p * p)], order[round(frac * p * p):]
    return {"train_x": x[train], "train_y": y[train], "test_x": x[test], "test_y": y[test]}


def first_step(history: list, key: str, threshold: float):
    """The first logged step at which history[key] reached `threshold`, or None."""
    return next((h["step"] for h in history if h[key] >= threshold), None)


class GrokfastEMA:
    """Grokfast-EMA (Lee et al. 2024, arXiv:2405.20233): keep an exponential moving average of
    each gradient, the slow part of its history, and add lamb times it back before the optimizer
    step. The average starts at the first gradient it sees."""

    def __init__(self, params, alpha: float = 0.98, lamb: float = 2.0):
        self.params, self.alpha, self.lamb = list(params), alpha, lamb
        self.ema = [None] * len(self.params)

    def apply(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.ema[i] = p.grad.copy() if self.ema[i] is None else self.alpha * self.ema[i] + (1 - self.alpha) * p.grad
            p.grad = p.grad + self.lamb * self.ema[i]


def _loss_and_accuracy(model, x, y):
    logits, _ = model(x)
    answer = logits[:, -1]  # the prediction made at the "=" token
    return F.cross_entropy(answer, y), float((answer.data.argmax(axis=-1) == y).mean())


def train(p: int = 97, frac: float = 0.4, steps: int = 10000, lr: float = 1e-3, weight_decay: float = 1.0,
          optimizer: str = "adamw", d_model: int = 128, n_head: int = 4, n_layer: int = 1, warmup: int = 10,
          eval_every: int = 100, seed: int = 0, log=None, grokfast_lamb: float = 0.0,
          grokfast_alpha: float = 0.98, stop_after: int | None = None, stop_threshold: float = 0.99) -> list:
    """Full-batch training with a constant lr after a short warmup. Every `eval_every` steps (and
    at the last) it logs the loss and accuracy on both parts, measured before that step's update.
    A nonzero `grokfast_lamb` filters the gradients with GrokfastEMA before each step. With
    `stop_after`, training ends at the first eval at least that many steps after test accuracy first
    reached `stop_threshold`, so a run is watched for a while after it generalises, not forever."""
    data = modular_addition(p, frac, seed)
    cfg = GPTConfig(vocab_size=p + 1, block_size=3, n_layer=n_layer, n_head=n_head, d_model=d_model)
    model = GPT(cfg, rng=np.random.default_rng([seed, 0]))
    opts = make_optimizers(model, lr, weight_decay, optimizer)
    fast = GrokfastEMA(model.parameters(), grokfast_alpha, grokfast_lamb) if grokfast_lamb else None
    history, reached = [], None
    for step in range(steps):
        for opt in opts:
            opt.lr = lr * min(1.0, (step + 1) / warmup)
        model.zero_grad()
        loss, train_acc = _loss_and_accuracy(model, data["train_x"], data["train_y"])
        if step % eval_every == 0 or step == steps - 1:
            with no_grad():
                test_loss, test_acc = _loss_and_accuracy(model, data["test_x"], data["test_y"])
            history.append({"step": step, "train_loss": loss.item(), "train_acc": train_acc,
                            "test_loss": test_loss.item(), "test_acc": test_acc})
            if log:
                log(history[-1])
            if stop_after is not None:
                if reached is None and test_acc >= stop_threshold:
                    reached = step
                if reached is not None and step >= reached + stop_after:
                    break
        loss.backward()
        if fast:
            fast.apply()
        for opt in opts:
            opt.step()
    return history
