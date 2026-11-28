"""Symmetric weight quantization: per-channel int8 and group-wise 4-bit (Dettmers et al. 2022;
Frantar et al. 2023 use the same group-wise layout).

A weight matrix is quantized along its input axis, the one a matrix product sums over, so each
output channel (int8) or each run of `group` consecutive inputs to one output (4-bit) gets its
own scale: the largest magnitude in it divided by the largest code (127 or 7). Codes are
round(w / scale); 4-bit codes are packed two to a byte, and scales are stored as float16.
"""
import copy

import numpy as np

LARGEST = {8: 127, 4: 7}


def quantize(w: np.ndarray, bits: int, group: int | None = None, axis: int = 0) -> dict:
    """Quantize a 2-D weight, reducing over `axis` (0 for a Linear's (in, out) weight, 1 for an
    embedding table, whose rows are both the embeddings and the tied head's output channels)."""
    if bits not in LARGEST or (bits == 4) != (group is not None) or (group is not None and group < 1):
        raise ValueError(f"use bits=8 with no group, or bits=4 with a group size; got {bits}, {group}")
    w = np.asarray(w, dtype=np.float32)
    w = w if axis == 0 else w.T
    rows, cols = w.shape
    group = group and min(group, rows)  # a group longer than the input is one scale per channel
    g = group or rows
    n_groups = -(-rows // g)
    padded = np.zeros((n_groups * g, cols), np.float32)  # zeros don't change a group's largest magnitude
    padded[:rows] = w
    blocks = padded.reshape(n_groups, g, cols)
    true = np.abs(blocks).max(axis=1) / LARGEST[bits]
    scale = true.astype(np.float16)
    low = scale.astype(np.float32) < true  # round up instead, so the largest weight fits the largest code
    scale[low] = np.nextafter(scale[low], np.float16(np.inf))
    safe = np.where(scale == 0, 1, scale).astype(np.float32)[:, None, :]
    codes = np.round(blocks / safe).astype(np.int8)
    codes = codes.reshape(n_groups * g, cols)[:rows]
    data = codes if bits == 8 else pack_int4(codes)
    return {"bits": bits, "group": group, "axis": axis, "shape": (rows, cols), "data": data, "scale": scale}


def codes(packed: dict) -> np.ndarray:
    """The integer codes, (rows, cols) along the quantized axis."""
    if packed["bits"] == 8:
        return packed["data"]
    return unpack_int4(packed["data"], packed["shape"])


def dequantize(packed: dict) -> np.ndarray:
    rows, _ = packed["shape"]
    g = packed["group"] or rows
    scale = np.repeat(packed["scale"].astype(np.float32), g, axis=0)[:rows]
    w = codes(packed).astype(np.float32) * scale
    return w if packed["axis"] == 0 else w.T


def pack_int4(codes: np.ndarray) -> np.ndarray:
    """Codes in [-8, 7], two per byte: the first in the low four bits."""
    flat = (codes.ravel().astype(np.int16) & 0xF).astype(np.uint8)
    if flat.size % 2:
        flat = np.append(flat, np.uint8(0))
    return flat[0::2] | (flat[1::2] << 4)


def unpack_int4(packed: np.ndarray, shape) -> np.ndarray:
    nibbles = np.stack([packed & 0xF, packed >> 4], axis=1).ravel()[:int(np.prod(shape))].astype(np.int8)
    return np.where(nibbles > 7, nibbles - 16, nibbles).astype(np.int8).reshape(shape)


def nbytes(packed: dict) -> int:
    return packed["data"].nbytes + packed["scale"].nbytes


def quantize_model(model, bits: int, group: int | None = None, names=None):
    """A copy of the model with the named matrices (default: every matrix) replaced by their
    quantize-dequantize round trip, and a report of the bytes the quantized model takes: the
    packed matrices plus every other parameter in float32."""
    q = copy.deepcopy(model)
    params = dict(q.named_parameters())
    names = [n for n, p in params.items() if p.data.ndim == 2] if names is None else list(names)
    report = {"quantized": {}, "float32_bytes": 4 * sum(p.size for p in params.values())}
    for name in names:
        p = params[name]
        packed = quantize(p.data, bits, group=group, axis=1 if name in ("wte.weight", "wpe.weight") else 0)
        p.data = dequantize(packed)
        report["quantized"][name] = nbytes(packed)
    rest = sum(p.size for n, p in params.items() if n not in report["quantized"])
    report["bytes"] = sum(report["quantized"].values()) + 4 * rest
    return q, report
