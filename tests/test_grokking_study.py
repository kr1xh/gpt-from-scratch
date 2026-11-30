import json

import pytest

from experiments import grokking as study
from experiments.runs import cached

RUNS = "adamw:1:0:0.6:0,muon:1:0:0.6:0,adamw:1:2:0.6:0,adamw:0.1:0:0.6:1"
TINY = ["--p", "5", "--steps", "20", "--d-model", "16", "--n-head", "2", "--eval-every", "5", "--runs", RUNS]


def test_cached_reuses_a_result_only_for_the_same_settings(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"value": len(calls)}
    path = tmp_path / "r.json"
    assert cached(path, {"a": 1}, compute) == {"value": 1}
    assert cached(path, {"a": 1}, compute) == {"value": 1} and len(calls) == 1
    assert cached(path, {"a": 2}, compute) == {"value": 2} and len(calls) == 2


def test_runs_are_parsed_as_optimizer_decay_grokfast_fraction_and_seed():
    assert study.parse_runs("adamw:0.1:0:0.3:0,muon:1:2:0.4:1") == [
        {"optimizer": "adamw", "weight_decay": 0.1, "grokfast_lamb": 0.0, "frac": 0.3, "seed": 0},
        {"optimizer": "muon", "weight_decay": 1.0, "grokfast_lamb": 2.0, "frac": 0.4, "seed": 1}]
    with pytest.raises(ValueError):
        study.parse_runs("lion:1:0:0.3:0")
    with pytest.raises(ValueError):
        study.parse_runs("adamw:1")


def test_run_names_say_everything_that_differs():
    run = {"optimizer": "adamw", "weight_decay": 1.0, "grokfast_lamb": 2.0, "frac": 0.3, "seed": 1}
    assert study.run_name(run) == "grokking-adamw-grokfast2-wd1-frac0.3-s1"
    assert study.run_name({**run, "grokfast_lamb": 0.0}) == "grokking-adamw-wd1-frac0.3-s1"


def test_one_row_per_run_with_the_steps_to_memorise_and_to_generalise(tmp_path):
    summary = study.main(["--out-dir", str(tmp_path), *TINY])
    runs = study.parse_runs(RUNS)
    assert [{k: r[k] for k in runs[0]} for r in summary["rows"]] == runs
    for run, r in zip(runs, summary["rows"]):
        saved = json.loads((tmp_path / "results" / f"{study.run_name(run)}.json").read_text())
        history = saved["result"]
        assert saved["settings"]["grokfast_lamb"] == run["grokfast_lamb"] and saved["settings"]["seed"] == run["seed"]
        assert r["final_test_acc"] == history[-1]["test_acc"] and r["final_train_acc"] == history[-1]["train_acc"]
        assert r["last_step"] == history[-1]["step"]
        for key in ("memorised_at", "generalised_at"):
            assert r[key] is None or 0 <= r[key] <= 19
        after = [h["test_acc"] for h in history if r["generalised_at"] is not None and h["step"] >= r["generalised_at"]]
        assert r["min_test_acc_after"] == (min(after) if after else None)
    assert json.loads((tmp_path / "results" / "grokking.json").read_text()) == summary
    assert (tmp_path / "docs" / "figures" / "grokking.png").stat().st_size > 1000


def test_finished_runs_are_not_trained_again(tmp_path, monkeypatch):
    first = study.main(["--out-dir", str(tmp_path), *TINY])
    monkeypatch.setattr(study.grokking, "train", lambda **kw: pytest.fail("a finished run was retrained"))
    assert study.main(["--out-dir", str(tmp_path), *TINY]) == first


def test_a_row_reports_the_lowest_test_accuracy_after_generalising_not_before():
    run = {"optimizer": "adamw", "weight_decay": 1.0, "grokfast_lamb": 0.0, "frac": 0.3, "seed": 0}
    history = [{"step": s, "train_acc": tr, "test_acc": te} for s, tr, te in
               ((0, 0.1, 0.0), (50, 1.0, 0.3), (100, 1.0, 0.995), (150, 1.0, 0.97), (200, 1.0, 1.0))]
    row = study.summarize(run, history)
    assert (row["memorised_at"], row["generalised_at"], row["min_test_acc_after"]) == (50, 100, 0.97)
    assert row["last_step"] == 200 and row["final_test_acc"] == 1.0 and row["name"] == study.run_name(run)
    never = study.summarize(run, history[:2])
    assert never["generalised_at"] is None and never["min_test_acc_after"] is None
