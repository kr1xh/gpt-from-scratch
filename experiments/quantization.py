"""Study: how small can the weights get before the model gets worse, and which matrices care?

Each checkpoint is scored on the whole validation split at full precision, with every matrix in
per-channel int8, in group-wise 4-bit (groups of 32 inputs), and in 4-bit with one scale per
channel (the control that shows what the groups buy). Then each matrix alone is put in group-wise
4-bit, and the rise in bits per character says how sensitive it is. Norm gains and biases stay in
float32 throughout.

    python -m experiments.quantization    # the two seed-0 models of experiments.modern_block, ~20 min

Writes results/quantization.json and docs/figures/quantization.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from scratchgpt import data, evaluate, quant, sample

CHECKPOINTS = ["models/modern_block-gpt2-s0.npz", "models/modern_block-modern-s0.npz"]


def short(matrix: str) -> str:
    """blocks.2.mlp.gate.weight -> 2 mlp.gate; wte.weight -> wte"""
    parts = matrix.removesuffix(".weight").split(".")
    return f"{parts[1]} {'.'.join(parts[2:])}" if parts[0] == "blocks" else parts[0]


def study_model(path: str, val, group: int) -> dict:
    model, tok = sample.load(path)
    ids = val(tok)

    def score(m):
        return evaluate.bits_per_byte(m, tok, ids)["bits_per_byte"]

    schemes = [{"scheme": "float32", "bits_per_byte": score(model),
                "bytes": quant.quantize_model(model, bits=8, names=[])[1]["bytes"]}]
    for name, bits, g in (("int8", 8, None), (f"int4-g{group}", 4, group), ("int4-channel", 4, 10**12)):
        q, report = quant.quantize_model(model, bits=bits, group=g)
        schemes.append({"scheme": name, "bits_per_byte": score(q), "bytes": report["bytes"]})
    # the embedding tables turned out the most sensitive, so: 4-bit everywhere except them
    params = dict(model.named_parameters())
    tables = [n for n in ("wte.weight", "wpe.weight") if n in params]
    emb, emb_report = quant.quantize_model(model, bits=8, names=tables)
    rest = [n for n, p in params.items() if p.data.ndim == 2 and n not in tables]
    mixed, mixed_report = quant.quantize_model(emb, bits=4, group=group, names=rest)
    vectors = sum(p.size for p in params.values() if p.data.ndim == 1)
    schemes.append({"scheme": f"int4-g{group}, int8 tables", "bits_per_byte": score(mixed),
                    "bytes": sum(emb_report["quantized"].values()) + sum(mixed_report["quantized"].values())
                    + 4 * vectors})
    base = schemes[0]["bits_per_byte"]
    per_matrix = []
    for name, p in model.named_parameters():
        if p.data.ndim == 2:
            q, _ = quant.quantize_model(model, bits=4, group=group, names=[name])
            per_matrix.append({"matrix": name, "params": int(p.size), "delta_bits": score(q) - base})
    return {"name": Path(path).stem.removeprefix("modern_block-"), "checkpoint": str(path),
            "schemes": schemes, "per_matrix": per_matrix}


INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLORS = ("#2a78d6", "#eb6834")
DISPLAY = {"gpt2-s0": "GPT-2 block", "modern-s0": "Modern block"}


def plot(summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = summary["models"]
    tallest = max(len(m["per_matrix"]) for m in models)
    fig, axes = plt.subplots(1, 1 + len(models), figsize=(5 + 3.6 * len(models), 0.26 * tallest + 2.2),
                             facecolor=SURFACE, gridspec_kw={"width_ratios": [1.5] + [1] * len(models)})
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=8)

    # left: one rise per scheme and model, so both models share one readable scale
    size = axes[0]
    size.grid(True, axis="x", color=GRID, linewidth=0.8)
    schemes = [r["scheme"] for r in models[0]["schemes"]][1:]
    y = np.arange(len(schemes))
    height = 0.8 / len(models)
    for i, (m, color) in enumerate(zip(models, COLORS)):
        base = m["schemes"][0]["bits_per_byte"]
        rises = [r["bits_per_byte"] - base for r in m["schemes"][1:]]
        bars = size.barh(y + (i - (len(models) - 1) / 2) * height, rises, height=height * 0.9, color=color,
                         label=DISPLAY.get(m["name"], m["name"]))
        for rect, value in zip(bars, rises):
            size.annotate(f"+{max(value, 0):.3f}", (max(value, 0), rect.get_y() + rect.get_height() / 2),
                          xytext=(3, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    kb = {r["scheme"]: r["bytes"] / 1024 for r in models[0]["schemes"]}
    size.set_yticks(y, [f"{s}\n{kb[s]:.0f} KB" for s in schemes])
    size.set_ylim(len(schemes) - 0.5, -0.5)
    size.set_xlim(0, max(r["bits_per_byte"] - m["schemes"][0]["bits_per_byte"]
                         for m in models for r in m["schemes"]) * 1.25)
    size.set_xlabel("rise in bits per character over float32", color=INK_2, fontsize=9)
    size.set_title(f"Whole model (float32: {kb['float32']:.0f} KB)", color=INK, fontsize=11, loc="left")
    size.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")

    group = summary["group"]
    limit = max(max(r["delta_bits"] for r in m["per_matrix"]) for m in models)
    for ax, m, color in zip(axes[1:], models, COLORS):
        rows = m["per_matrix"]
        y = np.arange(len(rows))
        deltas = [r["delta_bits"] for r in rows]
        ax.barh(y, deltas, height=0.7, color=color)
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.set_yticks(y, [short(r["matrix"]) for r in rows])
        ax.set_ylim(tallest - 0.5, -0.5)
        ax.set_xlim(min(0, min(deltas)) * 1.1, limit * 1.25)
        ax.grid(True, axis="x", color=GRID, linewidth=0.8)
        top = int(np.argmax(deltas))
        ax.annotate(f"+{deltas[top]:.3f}", (deltas[top], top), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
        ax.set_xlabel("rise in bits per character", color=INK_2, fontsize=9)
        ax.set_title(f"{DISPLAY.get(m['name'], m['name'])}: one matrix in 4-bit", color=INK, fontsize=11, loc="left")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+", default=CHECKPOINTS)
    ap.add_argument("--data", help="the text the models were trained on; default: TinyShakespeare")
    ap.add_argument("--group", type=int, default=32, help="inputs per scale in group-wise 4-bit")
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    text = Path(args.data).read_text(encoding="utf-8") if args.data else data.load_tinyshakespeare()

    def val(tok):
        return data.split(np.array(tok.encode(text)))[1]

    summary = {"group": args.group, "models": [study_model(p, val, args.group) for p in args.checkpoints]}
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "results" / "quantization.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    plot(summary, out / "docs" / "figures" / "quantization.png")
    for m in summary["models"]:
        for r in m["schemes"]:
            print(f"{m['name']:>8} {r['scheme']:>13}: {r['bits_per_byte']:.4f} bits/char, {r['bytes'] / 1024:7.1f} KB")
        worst = max(m["per_matrix"], key=lambda r: r["delta_bits"])
        print(f"{m['name']:>8} most sensitive in int4: {worst['matrix']} (+{worst['delta_bits']:.4f})")
    return summary


if __name__ == "__main__":
    main()
