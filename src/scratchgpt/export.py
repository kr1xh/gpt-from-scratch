"""Export a checkpoint for the browser demo (web/): model.json (config, tokenizer, tensor layout)
and model.bin (the tensors, little-endian). Matrices are int8, quantized per output channel as in
scratchgpt.quant, which cost +0.0003 bits per character in section 4. Everything else is float32.

Each int8 matrix is stored in its own layout, (in, out) for a Linear and (rows, dim) for an
embedding table, with one float32 scale per output channel: per column for a Linear
(scale_axis 1) and per row for a table (scale_axis 0). The scales are float16 values written
as float32, so the browser doesn't need to decode float16.

    python -m scratchgpt.export models/modern_block-modern-s0.npz web/weights
"""
import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from . import quant, sample
from .tokenizers import CharTokenizer

TABLES = ("wte.weight", "wpe.weight")  # quantized per row: each row is one embedding (and head output)


def export(model, tokenizer, out_dir) -> dict:
    if not isinstance(tokenizer, CharTokenizer):
        raise ValueError("the browser demo runs the char tokenizer only")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors, chunks, offset = {}, [], 0

    def add(array) -> int:
        nonlocal offset
        data = np.ascontiguousarray(array).tobytes()
        start = offset
        chunks.append(data)
        offset += len(data)
        pad = -offset % 4  # keep every float32 array 4-byte aligned for Float32Array views
        chunks.append(b"\0" * pad)
        offset += pad
        return start

    for name, w in model.state_dict().items():
        if w.ndim == 2:
            table = name in TABLES
            packed = quant.quantize(w, 8, axis=1 if table else 0)
            codes = packed["data"].T if table else packed["data"]  # back to the weight's own layout
            entry = {"dtype": "int8", "shape": list(w.shape), "offset": add(codes.astype(np.int8)),
                     "scale_axis": 0 if table else 1, "scale_count": int(packed["scale"].size)}
            entry["scale_offset"] = add(packed["scale"].astype("<f4").ravel())
        else:
            entry = {"dtype": "float32", "shape": list(w.shape), "offset": add(w.astype("<f4"))}
        tensors[name] = entry

    meta = {"config": dataclasses.asdict(model.config), "tokenizer": {"type": "char", "chars": tokenizer.chars},
            "tensors": tensors}
    (out / "model.json").write_text(json.dumps(meta), encoding="utf-8")
    (out / "model.bin").write_bytes(b"".join(chunks))
    return meta


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("out_dir")
    args = ap.parse_args(argv)
    model, tokenizer = sample.load(args.checkpoint)
    meta = export(model, tokenizer, args.out_dir)
    size = (Path(args.out_dir) / "model.bin").stat().st_size
    print(f"wrote {args.out_dir}/model.json and model.bin ({size / 1024:.0f} KB, {len(meta['tensors'])} tensors)")
    return meta


if __name__ == "__main__":
    main()
