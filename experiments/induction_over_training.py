"""Study (#28): do induction heads form if the section-3 model trains longer?

Olsson et al. 2022 see induction heads appear in a sudden phase change early in training. This
probes every checkpoint of one long run (train.py --keep-checkpoints) with the tools of section 5:
- the top prefix-matching score of any head, on random tokens repeated after n = block / 2
- the repeat gain: how much easier the repeated half of those sequences is than the first half
- the copy gain on real text: a validation snippet's loss after other text minus after itself,
  in the same positions, so only copying from the context can make it positive

    python -m scratchgpt.train --name interp-long --norm rms --mlp swiglu --pos rope --n-kv-head 2 \\
        --mlp-hidden 395 --steps 4500 --keep-checkpoints
    python -m experiments.induction_over_training --run interp-long

Writes results/induction_over_training.json and docs/figures/induction_over_training.png.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from experiments.interp import copy_pairs
from scratchgpt import data, interp, sample


def uniform_baseline(n: int) -> float:
    """The prefix-matching score of a head that spreads its attention evenly over what it can see:
    position t of the second half sees t + 1 tokens."""
    return float(np.mean(1 / (np.arange(n, 2 * n) + 1)))


def probe(model, tok, val, batch: int, seed: int) -> dict:
    n = model.config.block_size // 2
    repeated = interp.repeated_random_tokens(tok.vocab_size, n, batch, seed)
    scores = interp.prefix_matching_scores(interp.attention_maps(model, repeated), n)
    itself, other = copy_pairs(val, n, batch, seed)
    layer, head = divmod(int(np.argmax(scores)), scores.shape[1])
    return {"top_prefix_score": float(scores.max()), "top_head": [layer, head],
            "repeat_gain": interp.mean_loss(model, repeated[:, :n]) - interp.mean_loss(model, repeated, start=n),
            "copy_gain": interp.mean_loss(model, other, start=n) - interp.mean_loss(model, itself, start=n)}


INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8d8b85"


def plot(summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = summary["rows"]
    steps = [r["step"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), facecolor=SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.set_axisbelow(True)
        ax.grid(True, color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=9)
        ax.set_xlabel("training step", color=INK_2, fontsize=9)
    score, gains, loss = axes

    score.plot(steps, [r["top_prefix_score"] for r in rows], color=BLUE, linewidth=2, marker="o", markersize=4,
               label="best head")
    score.axhline(summary["uniform_baseline"], color=GRAY, linewidth=1, linestyle=(0, (3, 3)), label="even attention")
    score.set_title("Top prefix-matching score", color=INK, fontsize=11, loc="left")
    score.legend(frameon=False, fontsize=9, labelcolor=INK)

    gains.plot(steps, [r["copy_gain"] for r in rows], color=ORANGE, linewidth=2, marker="o", markersize=4,
               label="real text: after other text - after itself")
    gains.plot(steps, [r["repeat_gain"] for r in rows], color=GREEN, linewidth=2, marker="o", markersize=4,
               label="random tokens: first half - repeated half")
    gains.axhline(0, color=GRAY, linewidth=1, linestyle=(0, (3, 3)))
    gains.set_title("How much the context's earlier copy helps (nats)", color=INK, fontsize=11, loc="left")
    values = [r[k] for r in rows for k in ("copy_gain", "repeat_gain")]
    if values:  # room under the lines for the legend
        low, high = min(values + [0]), max(values + [0])
        gains.set_ylim(low - 0.6 * (high - low), high + 0.1 * (high - low))
    gains.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")

    loss.plot(steps, [r["train_loss"] for r in rows], color=BLUE, linewidth=2, label="train")
    loss.plot(steps, [r["val_loss"] for r in rows], color=ORANGE, linewidth=2, label="validation")
    loss.set_title("Loss (nats per character)", color=INK, fontsize=11, loc="left")
    loss.legend(frameon=False, fontsize=9, labelcolor=INK)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="interp-long", help="the train.py --name of a run with --keep-checkpoints")
    ap.add_argument("--data", help="the text the model was trained on; default: TinyShakespeare")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)

    evals = {e["step"]: e for e in json.loads((out / "results" / f"{args.run}.json").read_text())["evals"]}
    pattern = re.compile(rf"^{re.escape(args.run)}-step(\d+)\.npz$")
    checkpoints = sorted((int(m.group(1)), p) for p in (out / "models").iterdir() if (m := pattern.match(p.name)))
    text = Path(args.data).read_text(encoding="utf-8") if args.data else data.load_tinyshakespeare()

    rows, n = [], None
    for step, path in checkpoints:
        model, tok = sample.load(path)
        n = model.config.block_size // 2
        _, val = data.split(np.array(tok.encode(text)))
        rows.append({"step": step, "train_loss": evals[step]["train_loss"], "val_loss": evals[step]["val_loss"],
                     **probe(model, tok, val, args.batch, args.seed)})
        r = rows[-1]
        print(f"step {step:5d}  top score {r['top_prefix_score']:.4f}  copy gain {r['copy_gain']:+.4f}  "
              f"repeat gain {r['repeat_gain']:+.4f}  val {r['val_loss']:.4f}", flush=True)
    summary = {"run": args.run, "uniform_baseline": uniform_baseline(n) if n else None, "rows": rows}
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "results" / "induction_over_training.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    plot(summary, out / "docs" / "figures" / "induction_over_training.png")
    return summary


if __name__ == "__main__":
    main()
