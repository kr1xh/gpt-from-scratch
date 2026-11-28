import json

import numpy as np
import pytest

from experiments import quantization as study
from scratchgpt import data, evaluate, quant, sample, train

TEXT = "First Citizen:\nBefore we proceed any further, hear me speak.\n" * 40


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    out = tmp_path_factory.mktemp("trained")
    corpus = out / "corpus.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    common = ["--data", str(corpus), "--out-dir", str(out), "--n-layer", "2", "--n-head", "2", "--d-model", "16",
              "--block-size", "16", "--batch-size", "4", "--steps", "20", "--eval-every", "10", "--eval-iters", "1",
              "--warmup", "2"]
    train.main([*common, "--name", "gpt2"])
    train.main([*common, "--name", "modern", "--norm", "rms", "--mlp", "swiglu", "--pos", "rope"])
    return [out / "models" / "gpt2.npz", out / "models" / "modern.npz"], corpus


def run(tmp_path, checkpoints):
    paths, corpus = checkpoints
    return study.main(["--checkpoints", *map(str, paths), "--data", str(corpus), "--out-dir", str(tmp_path),
                       "--group", "8"])


def test_every_scheme_is_scored_and_sized_per_model(tmp_path, checkpoints):
    summary = run(tmp_path, checkpoints)
    assert [m["name"] for m in summary["models"]] == ["gpt2", "modern"]
    for m in summary["models"]:
        rows = {r["scheme"]: r for r in m["schemes"]}
        assert list(rows) == ["float32", "int8", "int4-g8", "int4-channel", "int4-g8, int8 tables"]
        tables = [n for n in ("wte.weight", "wpe.weight") if n in dict(sample.load(m["checkpoint"])[0].named_parameters())]
        model, tok = sample.load(m["checkpoint"])
        emb, emb_report = quant.quantize_model(model, bits=8, names=tables)
        rest = [n for n, p in model.named_parameters() if p.data.ndim == 2 and n not in tables]
        mixed, mixed_report = quant.quantize_model(emb, bits=4, group=8, names=rest)
        _, val = data.split(np.array(tok.encode(checkpoints[1].read_text(encoding="utf-8"))))
        mixed_row = rows["int4-g8, int8 tables"]
        assert mixed_row["bits_per_byte"] == evaluate.bits_per_byte(mixed, tok, val)["bits_per_byte"]
        vectors = sum(p.size for p in model.parameters() if p.data.ndim == 1)
        assert mixed_row["bytes"] == (sum(emb_report["quantized"].values()) + sum(mixed_report["quantized"].values())
                                      + 4 * vectors)
        assert rows["int4-g8"]["bytes"] < mixed_row["bytes"] < rows["int8"]["bytes"]
        model, tok = sample.load(m["checkpoint"])
        _, val = data.split(np.array(tok.encode(checkpoints[1].read_text(encoding="utf-8"))))
        assert rows["float32"]["bits_per_byte"] == evaluate.bits_per_byte(model, tok, val)["bits_per_byte"]
        q, report = quant.quantize_model(model, bits=4, group=8)
        assert rows["int4-g8"]["bits_per_byte"] == evaluate.bits_per_byte(q, tok, val)["bits_per_byte"]
        assert rows["int4-g8"]["bytes"] == report["bytes"]
        assert rows["float32"]["bytes"] == report["float32_bytes"]
        assert rows["int8"]["bytes"] < rows["float32"]["bytes"] / 3
        assert rows["int4-channel"]["bytes"] < rows["int4-g8"]["bytes"] < rows["int8"]["bytes"]


def test_each_matrix_is_quantized_alone_to_find_the_sensitive_ones(tmp_path, checkpoints):
    summary = run(tmp_path, checkpoints)
    for m in summary["models"]:
        model, tok = sample.load(m["checkpoint"])
        matrices = [n for n, p in model.named_parameters() if p.data.ndim == 2]
        assert [r["matrix"] for r in m["per_matrix"]] == matrices
        base = m["schemes"][0]["bits_per_byte"]
        _, val = data.split(np.array(tok.encode(checkpoints[1].read_text(encoding="utf-8"))))
        name = matrices[-1]
        q, _ = quant.quantize_model(model, bits=4, group=8, names=[name])
        expected = evaluate.bits_per_byte(q, tok, val)["bits_per_byte"] - base
        assert m["per_matrix"][-1]["delta_bits"] == pytest.approx(expected, abs=1e-12)
    modern = summary["models"][1]
    assert any("mlp.gate" in r["matrix"] for r in modern["per_matrix"])  # SwiGLU's three matrices
    assert "wpe.weight" not in [r["matrix"] for r in modern["per_matrix"]]  # RoPE has no table


def test_results_and_figure_are_written(tmp_path, checkpoints):
    summary = run(tmp_path, checkpoints)
    assert json.loads((tmp_path / "results" / "quantization.json").read_text()) == summary
    assert (tmp_path / "docs" / "figures" / "quantization.png").stat().st_size > 1000
