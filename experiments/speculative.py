"""Study: how many draft tokens does the target accept, and does speculative decoding save time?

The target is the modern block from experiments.modern_block (seed 0). Two drafts with the same
block design and tokenizer are trained for this: a tiny one (1 layer, width 32) and a small one
(2 layers, width 64). A third draft has no network: an order-5 n-gram count table of the training
text (scratchgpt.speculative.NGramDraft), whose order was picked by validation loss. From validation-text prompts, each draft proposes k tokens per round, greedy
and sampled at temperature 1, and the run is timed against the target generating alone with its
KV cache. Greedy output is checked to be the target's own.

    python -m experiments.speculative     # about 15 minutes, drafts included; time it on an idle CPU

Writes results/speculative.json and docs/figures/speculative.png.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments.runs import train_or_resume
from scratchgpt import data, sample, speculative

MODERN = ["--norm", "rms", "--mlp", "swiglu", "--pos", "rope"]
DRAFTS = {"tiny": ["--n-layer", "1", "--d-model", "32", "--n-head", "2"],
          "small": ["--n-layer", "2", "--d-model", "64", "--n-head", "4"]}
MODES = {"greedy": 0.0, "sampled": 1.0}


def predicted_speedup(acceptance: float, k: int, cost_ratio: float) -> float:
    """Leviathan et al. 2023: tokens per round over the cost of a round, in target passes."""
    tokens = k + 1 if acceptance >= 1 else (1 - acceptance ** (k + 1)) / (1 - acceptance)
    return tokens / (k * cost_ratio + 1)


def ngram_bits(draft, ids) -> float:
    """Bits per token of the n-gram draft on ids, each token read after the ones before it."""
    ids = list(ids)
    logp = [draft.log_probs(ids[max(0, i - draft.order):i])[ids[i]] for i in range(1, len(ids))]
    return float(-np.mean(logp) / np.log(2))


def timed(fn, repeats: int):
    """The result of the fastest of `repeats` runs, and its seconds."""
    best = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        seconds = time.perf_counter() - start
        if best is None or seconds < best[1]:
            best = (result, seconds)
    return best


def plain(model, prompts, tokens, temperature, seed):
    rng = np.random.default_rng(seed)
    kw = {"top_k": 1} if temperature == 0 else {"temperature": temperature}
    return [sample.generate(model, p, tokens, rng=rng, **kw) for p in prompts]


def spec(target, draft, prompts, tokens, k, temperature, seed):
    rng = np.random.default_rng(seed)
    runs = [speculative.generate(target, draft, p, tokens, k=k, temperature=temperature, rng=rng) for p in prompts]
    outs = [out for out, _ in runs]
    totals = {key: sum(s[key] for _, s in runs) for key in runs[0][1]}
    return outs, totals


INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLORS = {"tiny": "#2a78d6", "small": "#eb6834", "ngram": "#1baf7a"}
STYLES = {"greedy": "-", "sampled": (0, (4, 3))}


def plot(summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (acc, speed) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    for ax in (acc, speed):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=9)
        ax.set_xlabel("draft tokens per round, k", color=INK_2, fontsize=9)
    for draft in summary["drafts"]:
        for mode in MODES:
            rows = sorted((r for r in summary["rows"] if r["draft"] == draft and r["mode"] == mode),
                          key=lambda r: r["k"])
            ks = [r["k"] for r in rows]
            label = f"{draft} draft, {mode}"
            acc.plot(ks, [r["acceptance"] for r in rows], color=COLORS[draft], linestyle=STYLES[mode],
                     linewidth=2, marker="o", markersize=4, label=label)
            speed.plot(ks, [r["speedup"] for r in rows], color=COLORS[draft], linestyle=STYLES[mode],
                       linewidth=2, marker="o", markersize=4, label=label)
    acc.set_ylim(0, 1)
    acc.set_ylabel("share of draft tokens accepted", color=INK_2, fontsize=9)
    acc.set_title("Acceptance", color=INK, fontsize=11, loc="left")
    acc.legend(frameon=False, fontsize=8, labelcolor=INK)
    speed.axhline(1, color=INK_2, linewidth=1)
    speed.set_ylabel("speed-up over the target alone (wall clock)", color=INK_2, fontsize=9)
    speed.set_title("Speed-up (1 = no gain)", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="models/modern_block-modern-s0.npz")
    ap.add_argument("--data", help="the text the target was trained on; default: TinyShakespeare")
    ap.add_argument("--k", default="1,2,3,4,6,8")
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--prompt-length", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=112, help="new tokens per prompt")
    ap.add_argument("--repeats", type=int, default=3, help="timed runs; the fastest counts")
    ap.add_argument("--draft-steps", type=int, default=1500)
    ap.add_argument("--ngram-order", type=int, default=5, help="0 leaves out the n-gram draft")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=".")
    args, passthrough = ap.parse_known_args(argv)  # the rest go to train for the drafts
    out = Path(args.out_dir)
    ks = [int(k) for k in args.k.split(",")]

    target, tok = sample.load(args.target)
    text = Path(args.data).read_text(encoding="utf-8") if args.data else data.load_tinyshakespeare()
    train_ids, val = data.split(np.array(tok.encode(text)))
    starts = np.random.default_rng(args.seed).integers(0, len(val) - args.prompt_length, args.prompts)
    prompts = [val[None, s:s + args.prompt_length] for s in starts]

    baseline, baseline_seconds = {}, {}
    for mode, temperature in MODES.items():
        baseline[mode], baseline_seconds[mode] = timed(
            lambda: plain(target, prompts, args.tokens, temperature, args.seed), args.repeats)

    drafts, rows = {}, []
    names = [*DRAFTS, *(["ngram"] if args.ngram_order else [])]
    for name in names:
        if name == "ngram":
            draft = speculative.NGramDraft(train_ids, tok.vocab_size, order=args.ngram_order)
            info = {"params": sum(len(t) for t in draft.tables),  # contexts stored, not weights
                    "val_bits_per_byte": ngram_bits(draft, val)}
        else:
            run_name = f"speculative-draft-{name}"
            data_args = ["--data", args.data] if args.data else []
            metrics = train_or_resume(["--name", run_name, "--out-dir", str(out), *data_args, *passthrough, *MODERN,
                                       *DRAFTS[name], "--steps", str(args.draft_steps)])
            draft, draft_tok = sample.load(out / "models" / f"{run_name}.npz")
            ids = list(range(tok.vocab_size))
            if draft_tok.vocab_size != tok.vocab_size or draft_tok.decode(ids) != tok.decode(ids):
                raise ValueError(f"the {name} draft's tokenizer differs from the target's")
            info = {"params": metrics["config"]["params"], "val_bits_per_byte": metrics["final"]["val_bits_per_byte"]}
        _, draft_seconds = timed(lambda: plain(draft, prompts, args.tokens, 0.0, args.seed), args.repeats)
        cost_ratio = draft_seconds / baseline_seconds["greedy"]
        drafts[name] = {**info, "cost_ratio": cost_ratio}
        for k in ks:
            for mode, temperature in MODES.items():
                (outs, totals), seconds = timed(
                    lambda: spec(target, draft, prompts, args.tokens, k, temperature, args.seed), args.repeats)
                alpha = totals["accepted"] / totals["proposed"] if totals["proposed"] else 0.0
                rows.append({"draft": name, "k": k, "mode": mode, **totals, "acceptance": alpha,
                             "seconds": seconds, "speedup": baseline_seconds[mode] / seconds,
                             "predicted_speedup": predicted_speedup(alpha, k, cost_ratio),
                             "same_as_target": (all(np.array_equal(a, b) for a, b in zip(outs, baseline[mode]))
                                                if mode == "greedy" else None)})

    summary = {"target": str(args.target), "prompts": args.prompts, "tokens": args.tokens,
               "baseline_seconds": baseline_seconds, "drafts": drafts, "rows": rows}
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "results" / "speculative.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    plot(summary, out / "docs" / "figures" / "speculative.png")
    for r in rows:
        print(f"{r['draft']:>5} k={r['k']} {r['mode']:>7}: accepted {r['acceptance']:.2f}, "
              f"speed-up {r['speedup']:.2f} (predicted {r['predicted_speedup']:.2f})")
    return summary


if __name__ == "__main__":
    main()
