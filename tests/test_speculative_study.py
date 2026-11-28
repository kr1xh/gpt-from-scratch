import json

import pytest

from experiments import speculative as study
from scratchgpt import train

TEXT = "First Citizen:\nBefore we proceed any further, hear me speak.\n" * 40
SMALL = ["--n-layer", "1", "--n-head", "2", "--d-model", "16", "--block-size", "32", "--batch-size", "4",
         "--steps", "20", "--eval-every", "10", "--eval-iters", "1", "--warmup", "2"]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    out = tmp_path_factory.mktemp("spec")
    corpus = out / "corpus.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    train.main(["--data", str(corpus), "--out-dir", str(out), "--name", "target", *SMALL, "--n-layer", "2"])
    return out, corpus


def run(setup):
    out, corpus = setup
    return study.main(["--target", str(out / "models" / "target.npz"), "--data", str(corpus), "--out-dir", str(out),
                       "--k", "1,3", "--prompts", "2", "--prompt-length", "4", "--tokens", "10", "--repeats", "1",
                       "--draft-steps", "20", *[a for a in SMALL if a not in ("--steps", "20")]])


def test_every_draft_k_and_mode_is_measured_and_greedy_output_matches(setup):
    summary = run(setup)
    rows = summary["rows"]
    assert {(r["draft"], r["k"], r["mode"]) for r in rows} == {
        (d, k, m) for d in study.DRAFTS for k in (1, 3) for m in ("greedy", "sampled")}
    for r in rows:
        assert 0 <= r["acceptance"] <= 1
        assert r["accepted"] <= r["proposed"]
        base = summary["baseline_seconds"][r["mode"]]
        assert r["speedup"] == pytest.approx(base / r["seconds"])
        if r["mode"] == "greedy":
            assert r["same_as_target"] is True
    for name in study.DRAFTS:
        assert 0 < summary["drafts"][name]["cost_ratio"]  # a draft step against a target step


def test_the_predicted_speedup_follows_leviathan_et_al():
    # expected tokens per round (1 - a^(k+1)) / (1 - a), over the cost of k draft steps and a target pass
    assert study.predicted_speedup(0.5, 3, 0.1) == pytest.approx((1 - 0.5 ** 4) / 0.5 / 1.3)
    assert study.predicted_speedup(1.0, 3, 0.0) == pytest.approx(4)  # every draft kept, drafts free


def test_drafts_are_reused_and_results_and_figure_written(setup, monkeypatch):
    first = run(setup)
    monkeypatch.setattr(train, "main", lambda *a: pytest.fail("a finished draft was retrained"))
    second = run(setup)
    assert {r["draft"] for r in second["rows"]} == {r["draft"] for r in first["rows"]}
    out, _ = setup
    assert json.loads((out / "results" / "speculative.json").read_text()) == second
    assert (out / "docs" / "figures" / "speculative.png").stat().st_size > 1000
