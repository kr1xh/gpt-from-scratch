import json

import numpy as np
import pytest

from experiments import induction_over_training as study
from experiments.interp import copy_pairs
from scratchgpt import data, interp, sample, train

TEXT = "First Citizen:\nBefore we proceed any further, hear me speak.\n" * 40


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    out = tmp_path_factory.mktemp("long")
    corpus = out / "corpus.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    train.main(["--data", str(corpus), "--out-dir", str(out), "--name", "long", "--n-layer", "2", "--n-head", "2",
                "--d-model", "16", "--block-size", "16", "--batch-size", "4", "--steps", "12", "--eval-every", "5",
                "--eval-iters", "1", "--warmup", "2", "--keep-checkpoints"])
    return out, corpus


def run(setup):
    out, corpus = setup
    return study.main(["--run", "long", "--data", str(corpus), "--out-dir", str(out), "--batch", "4"])


def test_one_row_per_checkpoint_in_step_order_with_the_losses_logged_at_that_eval(setup):
    summary = run(setup)
    out, _ = setup
    assert [r["step"] for r in summary["rows"]] == [0, 5, 10, 11]
    evals = {e["step"]: e for e in json.loads((out / "results" / "long.json").read_text())["evals"]}
    for r in summary["rows"]:
        assert r["train_loss"] == evals[r["step"]]["train_loss"] and r["val_loss"] == evals[r["step"]]["val_loss"]
        assert 0 <= r["top_prefix_score"] <= 1


def test_copy_gain_and_scores_match_the_interp_tools_directly(setup):
    summary = run(setup)
    out, corpus = setup
    model, tok = sample.load(out / "models" / "long-step10.npz")
    n = model.config.block_size // 2
    _, val = data.split(np.array(tok.encode(corpus.read_text(encoding="utf-8"))))
    itself, other = copy_pairs(val, n, 4, 0)
    gain = interp.mean_loss(model, other, start=n) - interp.mean_loss(model, itself, start=n)
    repeated = interp.repeated_random_tokens(tok.vocab_size, n, 4, 0)
    scores = interp.prefix_matching_scores(interp.attention_maps(model, repeated), n)
    row = next(r for r in summary["rows"] if r["step"] == 10)
    assert row["copy_gain"] == pytest.approx(gain)
    assert row["top_prefix_score"] == pytest.approx(float(scores.max()))
    assert row["repeat_gain"] == pytest.approx(interp.mean_loss(model, repeated[:, :n])
                                                - interp.mean_loss(model, repeated, start=n))


def test_the_uniform_attention_baseline_is_the_mean_of_one_over_the_keys_seen():
    assert study.uniform_baseline(64) == pytest.approx(0.01077, abs=1e-5)  # the value quoted in section 5
    assert study.uniform_baseline(2) == pytest.approx((1 / 3 + 1 / 4) / 2)


def test_results_and_figure_are_written(setup):
    summary = run(setup)
    out, _ = setup
    assert json.loads((out / "results" / "induction_over_training.json").read_text()) == summary
    assert (out / "docs" / "figures" / "induction_over_training.png").stat().st_size > 1000
