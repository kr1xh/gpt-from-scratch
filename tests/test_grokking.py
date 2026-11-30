"""Modular addition: the data, a full-batch trainer, and the steps at which accuracy jumps."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scratchgpt import grokking


@settings(max_examples=20, deadline=None)
@given(p=st.integers(2, 23), frac=st.floats(0.1, 0.9), seed=st.integers(0, 99))
def test_every_pair_lands_in_exactly_one_split_with_its_sum_mod_p(p, frac, seed):
    data = grokking.modular_addition(p, frac, seed)
    x = np.concatenate([data["train_x"], data["test_x"]])
    y = np.concatenate([data["train_y"], data["test_y"]])
    assert sorted(map(tuple, x[:, :2])) == [(a, b) for a in range(p) for b in range(p)]
    assert (x[:, 2] == p).all()  # the "=" token
    np.testing.assert_array_equal(y, (x[:, 0] + x[:, 1]) % p)
    assert len(data["train_x"]) == round(frac * p * p)


def test_the_split_depends_only_on_the_seed():
    a, b = grokking.modular_addition(11, 0.5, seed=3), grokking.modular_addition(11, 0.5, seed=3)
    np.testing.assert_array_equal(a["train_x"], b["train_x"])
    assert not np.array_equal(a["train_x"], grokking.modular_addition(11, 0.5, seed=4)["train_x"])


def test_first_step_finds_where_a_curve_reaches_a_threshold():
    history = [{"step": s, "test_acc": acc} for s, acc in ((0, 0.0), (10, 0.5), (20, 0.995), (30, 1.0))]
    assert grokking.first_step(history, "test_acc", 0.99) == 20
    assert grokking.first_step(history, "test_acc", 0.5) == 10  # reaching the threshold is enough
    assert grokking.first_step(history, "test_acc", 1.01) is None


def test_full_batch_training_memorises_the_training_pairs():
    # lr 3e-3: at 1e-2 the loss spikes and settles with a few pairs still wrong
    history = grokking.train(p=7, frac=0.8, steps=300, lr=3e-3, weight_decay=0.0, d_model=32, n_head=2,
                             eval_every=50, seed=0)
    assert [h["step"] for h in history] == [0, 50, 100, 150, 200, 250, 299]
    assert history[0]["train_acc"] < 0.5 and history[-1]["train_acc"] == 1.0
    for h in history:
        assert 0 <= h["test_acc"] <= 1 and h["train_loss"] > 0 and np.isfinite(h["test_loss"])


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_the_same_seed_gives_the_same_run(optimizer):
    run = dict(p=5, frac=0.6, steps=5, lr=1e-2, weight_decay=1.0, d_model=16, n_head=2, eval_every=2,
               seed=1, optimizer=optimizer)
    assert grokking.train(**run) == grokking.train(**run)


def test_grokfast_adds_lambda_times_the_gradient_ema_and_starts_the_ema_at_the_first_gradient():
    from scratchgpt.tensor import Tensor
    w = Tensor(np.zeros(3), requires_grad=True)
    fast = grokking.GrokfastEMA([w], alpha=0.9, lamb=2.0)
    g1, g2 = np.array([1.0, -2.0, 0.5]), np.array([3.0, 0.0, -1.0])
    w.grad = g1.copy()
    fast.apply()
    np.testing.assert_allclose(w.grad, g1 + 2.0 * g1)
    w.grad = g2.copy()
    fast.apply()
    ema = 0.9 * g1 + 0.1 * g2
    np.testing.assert_allclose(w.grad, g2 + 2.0 * ema)


def test_grokfast_skips_parameters_without_a_gradient():
    from scratchgpt.tensor import Tensor
    w = Tensor(np.zeros(2), requires_grad=True)
    grokking.GrokfastEMA([w]).apply()
    assert w.grad is None


def test_training_with_grokfast_changes_the_run_and_lamb_zero_does_not():
    kw = dict(p=7, frac=0.5, steps=3, eval_every=1, d_model=16, n_head=2, seed=0)
    plain = grokking.train(**kw)
    off = grokking.train(**kw, grokfast_lamb=0.0)
    on = grokking.train(**kw, grokfast_lamb=2.0)
    assert [h["train_loss"] for h in off] == [h["train_loss"] for h in plain]
    assert on[-1]["train_loss"] != plain[-1]["train_loss"]


def test_training_stops_a_set_number_of_steps_after_test_accuracy_first_reaches_the_threshold():
    kw = dict(p=7, frac=0.5, steps=40, eval_every=5, d_model=16, n_head=2, seed=0)
    history = grokking.train(**kw, stop_after=10, stop_threshold=0.0)  # reached at step 0
    assert [h["step"] for h in history] == [0, 5, 10]
    assert [h["step"] for h in grokking.train(**kw, stop_after=None)][-1] == 39  # no early stop


def test_the_early_stop_counts_from_the_first_eval_that_reaches_the_threshold(monkeypatch):
    real = grokking._loss_and_accuracy
    scripted = iter([0.2, 0.5, 0.995, 0.97] + [1.0] * 10)  # test accuracy at steps 0, 5, 10, 15, ...
    test_size = len(grokking.modular_addition(7, 0.5)["test_y"])

    def fake(model, x, y):
        loss, acc = real(model, x, y)
        return (loss, next(scripted)) if len(y) == test_size else (loss, acc)
    monkeypatch.setattr(grokking, "_loss_and_accuracy", fake)
    history = grokking.train(p=7, frac=0.5, steps=60, eval_every=5, d_model=16, n_head=2, seed=0, stop_after=10)
    assert [h["step"] for h in history] == [0, 5, 10, 15, 20]  # 0.995 first at step 10, then 10 more steps
