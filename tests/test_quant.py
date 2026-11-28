"""Weight quantization: per-channel int8, group-wise 4-bit, packed, and applied to a GPT."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

from scratchgpt import quant
from scratchgpt.nn import GPT, GPTConfig
from scratchgpt.tensor import no_grad

CFG = GPTConfig(vocab_size=11, block_size=8, n_layer=2, n_head=2, d_model=16)

weights = hnp.arrays(np.float32, hnp.array_shapes(min_dims=2, max_dims=2, min_side=1, max_side=70),
                     elements=st.floats(-4, 4, width=32))


def scales_per_element(packed, shape):
    """The scale each element of the (rows, cols) weight was quantized with, reducing over rows."""
    rows = shape[0]
    group = packed["group"] or rows
    return np.repeat(packed["scale"].astype(np.float32), group, axis=0)[:rows]


@settings(max_examples=60, deadline=None)
@given(weights, st.sampled_from([(8, None), (4, 32), (4, 5)]))
def test_rounding_error_is_at_most_half_a_step(w, scheme):
    bits, group = scheme
    packed = quant.quantize(w, bits, group=group, axis=0)
    back = quant.dequantize(packed)
    assert back.shape == w.shape and back.dtype == np.float32
    step = scales_per_element(packed, w.shape)
    assert np.all(np.abs(back - w) <= step / 2 * (1 + 1e-6) + 1e-12)  # half a stored step: nothing clipped
    assert np.abs(quant.codes(packed)).max() <= quant.LARGEST[bits]


@pytest.mark.parametrize("top", [1e-2, 1e-4, 1e-6])
@pytest.mark.parametrize("bits, group", [(8, None), (4, 32)])
def test_the_stored_float16_scale_never_rounds_below_the_true_one(top, bits, group):
    # below float16's normal range (scales under 6e-5) rounding to nearest can lose most of the
    # scale; a smaller stored scale would push the largest weight past the largest code
    w = np.linspace(-1.3 * top, 1.1 * top, 64, dtype=np.float32).reshape(64, 1)
    packed = quant.quantize(w, bits, group=group)
    stored = packed["scale"].astype(np.float32)
    assert np.all(stored * quant.LARGEST[bits] >= np.abs(w).reshape(-1, group or 64, 1).max(axis=1))
    step = scales_per_element(packed, w.shape)
    assert np.all(np.abs(quant.dequantize(packed) - w) <= step / 2 * (1 + 1e-6))


def test_int8_has_one_scale_per_output_channel_from_its_largest_weight():
    w = np.array([[1.0, -2.0, 0.0], [-0.3, 1.2, 0.0]], dtype=np.float32)  # (in=2, out=3)
    with np.errstate(all="raise"):  # the all-zero channel must not divide 0 by 0
        packed = quant.quantize(w, 8, axis=0)
    np.testing.assert_allclose(packed["scale"].astype(np.float32).ravel(), [1 / 127, 2 / 127, 0], rtol=1e-3)
    np.testing.assert_array_equal(quant.codes(packed), [[127, -127, 0], [-38, 76, 0]])  # -38.1 and 76.2
    np.testing.assert_array_equal(quant.dequantize(packed)[:, 2], 0)  # an all-zero channel stays zero


def test_4_bit_groups_run_along_the_input_axis_and_the_last_may_be_short():
    w = np.zeros((5, 2), dtype=np.float32)
    w[:3, 0], w[3:, 0] = 0.7, 7.0  # groups of 3: rows 0-2 and rows 3-4 (short)
    packed = quant.quantize(w, 4, group=3, axis=0)
    assert packed["scale"].shape == (2, 2)
    np.testing.assert_allclose(packed["scale"].astype(np.float32)[:, 0], [0.1, 1.0], rtol=1e-3)
    np.testing.assert_allclose(quant.dequantize(packed), w, rtol=1e-3)


def test_a_group_longer_than_the_input_is_one_scale_per_channel():
    w = np.random.default_rng(0).normal(size=(40, 3)).astype(np.float32)
    whole = quant.quantize(w, 4, group=10**12)  # no padding to the group's length
    assert whole["scale"].shape == (1, 3)
    np.testing.assert_array_equal(quant.dequantize(whole), quant.dequantize(quant.quantize(w, 4, group=40)))


def test_axis_1_quantizes_each_row():
    w = np.array([[1.0, 2.0], [10.0, -20.0]], dtype=np.float32)
    rows = quant.quantize(w, 8, axis=1)
    np.testing.assert_allclose(rows["scale"].astype(np.float32).ravel(), [2 / 127, 20 / 127], rtol=1e-3)
    np.testing.assert_allclose(quant.dequantize(rows), w, rtol=1e-2)


@given(st.integers(1, 9), st.integers(1, 9))
def test_two_4_bit_codes_share_a_byte(rows, cols):
    codes = np.random.default_rng(rows * 10 + cols).integers(-8, 8, (rows, cols)).astype(np.int8)
    packed = quant.pack_int4(codes)
    assert packed.dtype == np.uint8 and packed.size == (codes.size + 1) // 2
    np.testing.assert_array_equal(quant.unpack_int4(packed, codes.shape), codes)


def test_size_counts_codes_and_float16_scales():
    w = np.ones((64, 10), dtype=np.float32)
    assert quant.nbytes(quant.quantize(w, 8, axis=0)) == 640 + 2 * 10
    assert quant.nbytes(quant.quantize(w, 4, group=32, axis=0)) == 320 + 2 * 2 * 10
    assert quant.nbytes(quant.quantize(np.ones((5, 1), np.float32), 4, group=32, axis=0)) == 3 + 2


def test_bad_schemes_are_rejected():
    w = np.ones((4, 4), np.float32)
    for bits, group in ((3, None), (4, None), (4, 0)):
        with pytest.raises(ValueError):
            quant.quantize(w, bits, group=group)


def model():
    return GPT(CFG, rng=np.random.default_rng(0))


def test_quantizing_a_model_copies_it_and_changes_only_the_named_matrices():
    original = model()
    before = original.state_dict()
    q, report = quant.quantize_model(original, bits=4, group=8, names=["blocks.1.mlp.layers.0.weight"])
    np.testing.assert_array_equal(original.state_dict()["blocks.1.mlp.layers.0.weight"],
                                  before["blocks.1.mlp.layers.0.weight"])  # the original is untouched
    after = q.state_dict()
    for name, value in before.items():
        if name == "blocks.1.mlp.layers.0.weight":
            assert not np.array_equal(after[name], value)
        else:
            np.testing.assert_array_equal(after[name], value)
    assert list(report["quantized"]) == ["blocks.1.mlp.layers.0.weight"]


def test_by_default_every_matrix_is_quantized_and_vectors_stay_float():
    q, report = quant.quantize_model(model(), bits=8)
    names = dict(model().named_parameters())
    assert set(report["quantized"]) == {n for n, p in names.items() if p.data.ndim == 2}
    floats = sum(p.size for p in names.values() if p.data.ndim == 1)
    assert report["bytes"] == sum(report["quantized"].values()) + 4 * floats
    assert report["float32_bytes"] == 4 * sum(p.size for p in names.values())


def test_the_tied_embedding_is_quantized_per_token_and_stays_tied():
    q, _ = quant.quantize_model(model(), bits=8, names=["wte.weight", "wpe.weight"])
    for table in ("wte", "wpe"):  # embedding tables get a scale per row: per token, per position
        w = getattr(model(), table).weight.data
        np.testing.assert_allclose(getattr(q, table).weight.data, quant.dequantize(quant.quantize(w, 8, axis=1)))
    idx = np.array([[1, 2, 3]])
    with no_grad():
        logits = q(idx)[0].data
        x = q.ln_f(q.blocks[1](q.blocks[0](q.wte(idx) + q.wpe.weight[:3])))
        np.testing.assert_allclose(logits, (x @ q.wte.weight.T).data, rtol=1e-5)  # the head reads the same table


def test_int8_barely_changes_the_output_and_4_bit_changes_it_more():
    m = model()
    idx = np.random.default_rng(1).integers(0, 11, (2, 8))
    with no_grad():
        exact = m(idx)[0].data
        err8 = np.abs(quant.quantize_model(m, bits=8)[0](idx)[0].data - exact).max()
        err4 = np.abs(quant.quantize_model(m, bits=4, group=8)[0](idx)[0].data - exact).max()
    assert err8 < 0.01 and err4 > err8
