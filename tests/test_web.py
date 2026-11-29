"""The browser demo's JavaScript model (web/model.js) against the Python one, run under node."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scratchgpt import export, quant
from scratchgpt.nn import GPT, GPTConfig
from scratchgpt.tokenizers import CharTokenizer

WEB = Path(__file__).resolve().parents[1] / "web"
NODE = shutil.which("node")
TEXT = "First Citizen:\nBefore we proceed any further, hear me speak.\n"
CONFIGS = {
    "gpt2": dict(block_size=16, n_layer=2, n_head=2, d_model=16),
    "modern": dict(block_size=16, n_layer=2, n_head=4, d_model=16, norm="rms", mlp="swiglu", pos="rope", n_kv_head=2),
}


def model(name):
    tok = CharTokenizer.train(TEXT)
    m = GPT(GPTConfig(vocab_size=tok.vocab_size, **CONFIGS[name]), rng=np.random.default_rng(0))
    rng = np.random.default_rng(1)
    for name, p in m.named_parameters():  # sharper than a fresh init, so differences show in the logits
        p.data = p.data * 5
        if name.endswith("bias"):  # biases start at zero; a trained model's aren't
            p.data = rng.normal(0, 0.5, p.shape).astype(np.float32)
    return m, tok


def node(out_dir, tokens, split):
    script = WEB / "parity.mjs"
    result = subprocess.run([NODE, str(script), str(out_dir), json.dumps(tokens), str(split)],
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def test_export_writes_int8_matrices_that_dequantize_like_quant(tmp_path):
    m, tok = model("modern")
    export.export(m, tok, tmp_path)
    meta = json.loads((tmp_path / "model.json").read_text())
    assert meta["config"] == {**vars(m.config)}
    assert meta["tokenizer"] == {"type": "char", "chars": tok.chars}
    blob = (tmp_path / "model.bin").read_bytes()
    state = m.state_dict()
    for name, t in meta["tensors"].items():
        if t["dtype"] == "int8":
            codes = np.frombuffer(blob, np.int8, int(np.prod(t["shape"])), t["offset"]).reshape(t["shape"])
            scale = np.frombuffer(blob, np.float32, t["scale_count"], t["scale_offset"])
            per = scale[None, :] if t["scale_axis"] == 1 else scale[:, None]
            axis = 1 if name in ("wte.weight", "wpe.weight") else 0
            expected = quant.dequantize(quant.quantize(state[name], 8, axis=axis))
            np.testing.assert_array_equal(codes * per, expected)
        else:
            values = np.frombuffer(blob, np.float32, int(np.prod(t["shape"])), t["offset"]).reshape(t["shape"])
            np.testing.assert_array_equal(values, state[name])
    assert set(meta["tensors"]) == set(state)


def test_export_refuses_a_tokenizer_the_demo_cannot_run(tmp_path):
    from scratchgpt.tokenizers import BPETokenizer
    m, _ = model("gpt2")
    with pytest.raises(ValueError, match="char"):
        export.export(m, BPETokenizer.train(TEXT, 260), tmp_path)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize("name", CONFIGS)
def test_js_logits_match_the_int8_python_model_with_and_without_the_cache(tmp_path, name):
    m, tok = model(name)
    export.export(m, tok, tmp_path)
    reference, _ = quant.quantize_model(m, 8)  # the weights the browser runs
    tokens = tok.encode("Before we pro")
    expected = reference(np.array([tokens]))[0].data[0]
    js = node(tmp_path, tokens, split=4)  # the cached run feeds 4 tokens, then one at a time
    np.testing.assert_allclose(np.array(js["full"]), expected, atol=1e-4)
    np.testing.assert_allclose(np.array(js["cached"]), expected, atol=1e-4)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_js_generation_runs_past_the_context_window_and_is_reproducible(tmp_path):
    m, tok = model("modern")
    export.export(m, tok, tmp_path)
    result = subprocess.run([NODE, str(WEB / "generate.test.mjs"), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "ok"
