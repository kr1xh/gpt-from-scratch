"""Speculative decoding must change how fast the target generates, never what it generates."""
import math

import numpy as np
import pytest

from scratchgpt import speculative
from scratchgpt.nn import GPT, GPTConfig
from scratchgpt.sample import generate
from scratchgpt.tensor import no_grad

TARGETS = {
    "gpt2": GPTConfig(vocab_size=13, block_size=24, n_layer=2, n_head=2, d_model=16),
    "modern": GPTConfig(vocab_size=13, block_size=24, n_layer=2, n_head=4, d_model=16, norm="rms", mlp="swiglu",
                        pos="rope", n_kv_head=2),
}
DRAFT = GPTConfig(vocab_size=13, block_size=24, n_layer=1, n_head=2, d_model=8)


def gpt(cfg, seed):
    m = GPT(cfg, rng=np.random.default_rng(seed))
    for p in m.parameters():  # sharper, more varied distributions than a fresh init gives
        p.data = p.data * 4
    return m


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("draft_is_target", [False, True])
def test_greedy_speculative_output_is_the_targets_greedy_output(name, k, draft_is_target):
    target = gpt(TARGETS[name], 0)
    draft = target if draft_is_target else gpt(DRAFT, 1)
    prompt = np.array([[3, 1, 4]])
    expected = generate(target, prompt, 20, top_k=1)
    out, stats = speculative.generate(target, draft, prompt, 20, k=k, temperature=0)
    np.testing.assert_array_equal(out, expected)
    assert stats["accepted"] <= stats["proposed"]
    if draft_is_target:  # every draft token is what the target would pick
        assert stats["accepted"] == stats["proposed"]
        assert stats["target_calls"] == math.ceil(20 / (k + 1))
        assert stats["draft_calls"] + stats["target_calls"] == 20  # no draft token past the request


def test_an_unrelated_draft_still_has_some_tokens_rejected():
    _, stats = speculative.generate(gpt(TARGETS["gpt2"], 0), gpt(DRAFT, 1), np.array([[3, 1, 4]]), 20, k=4,
                                    temperature=0)
    assert stats["accepted"] < stats["proposed"]
    # each round adds the accepted drafts plus one token from the target, until 20 are reached
    assert stats["accepted"] + stats["target_calls"] >= 20


def test_accepting_or_resampling_one_draft_token_reproduces_the_target_distribution_exactly():
    p = np.array([0.5, 0.3, 0.15, 0.05])
    q = np.array([0.1, 0.6, 0.1, 0.2])
    accept = speculative.acceptance(p, q)  # chance of keeping each drafted token
    resample = speculative.residual(p, q)  # where a rejection resamples from
    np.testing.assert_allclose(resample.sum(), 1)
    reject = (q * (1 - accept)).sum()
    np.testing.assert_allclose(q * accept + reject * resample, p, atol=1e-12)


def test_when_the_draft_equals_the_target_nothing_is_rejected():
    p = np.array([0.2, 0.8])
    np.testing.assert_array_equal(speculative.acceptance(p, p), 1)


def test_sampled_speculative_tokens_follow_the_targets_distribution():
    cfg = GPTConfig(vocab_size=3, block_size=8, n_layer=1, n_head=1, d_model=8)
    target, draft = gpt(cfg, 2), gpt(cfg, 3)
    prompt = np.array([[0, 2]])
    with no_grad():
        first = speculative.probabilities(target(prompt)[0].data[0, -1], 1.0)
        second = np.stack([speculative.probabilities(target(np.array([[0, 2, a]]))[0].data[0, -1], 1.0)
                           for a in range(3)])
    exact = first[:, None] * second  # the target's own chance of each pair of next tokens
    rng = np.random.default_rng(4)
    n = 3000
    counts = np.zeros((3, 3))
    for _ in range(n):
        out, _ = speculative.generate(target, draft, prompt, 2, k=2, temperature=1.0, rng=rng)
        counts[out[0, 2], out[0, 3]] += 1
    se = np.sqrt(exact * (1 - exact) / n)
    assert np.all(np.abs(counts / n - exact) < 4.5 * se + 1e-3)


def test_temperature_scales_the_logits_before_the_softmax():
    logits = np.array([2.0, 0.0])
    np.testing.assert_allclose(speculative.probabilities(logits, 0.5), [1 / (1 + math.exp(-4)), 1 / (1 + math.exp(4))])


@pytest.mark.parametrize("bad", [dict(k=0), dict(max_new_tokens=22), dict(prompt=np.array([[1], [2]])),
                                 dict(temperature=-1.0)])
def test_bad_requests_are_rejected(bad):
    args = dict(prompt=np.array([[1, 2, 3]]), max_new_tokens=5, k=2, temperature=0)
    args.update(bad)
    m = gpt(TARGETS["gpt2"], 0)
    with pytest.raises(ValueError):
        speculative.generate(m, m, args.pop("prompt"), **args)


def test_draft_and_target_must_share_a_vocabulary():
    other = GPT(GPTConfig(vocab_size=7, block_size=24, n_layer=1, n_head=1, d_model=8))
    with pytest.raises(ValueError):
        speculative.generate(gpt(TARGETS["gpt2"], 0), other, np.array([[1]]), 3, k=2)
