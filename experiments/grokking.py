"""Study: when does a transformer trained on part of a + b mod p generalise to the rest, and how
do the optimizer, weight decay and the amount of data change that?

Each run trains a 1-layer transformer full batch on a fixed random part of the addition table
(Power et al. 2022) with a constant learning rate, logging train and test accuracy. A run has
memorised when its training accuracy reaches 99%, and generalised when its test accuracy does.
It then trains --stop-after more steps, to see whether the solution holds (it collapses again for
Muon in some settings, arXiv:2608.07436), or stops at --steps.

The default runs, each optimizer:weight decay:Grokfast lambda:training fraction:seed:
- AdamW, Muon and AdamW with Grokfast-EMA (Lee et al. 2024), two seeds each, at 30% of the table
- AdamW with less weight decay (0.1 and 0), and AdamW on 20% and 40% of the table

    python -m experiments.grokking     # about 3 hours on a 4-core CPU

Finished runs are reused. Writes results/<run name>.json per run, results/grokking.json and
docs/figures/grokking.png.
"""
import argparse
import json
from pathlib import Path

from experiments.runs import cached
from scratchgpt import grokking
from scratchgpt.train import OPTIMIZERS

RUNS = ("adamw:1:0:0.3:0,adamw:1:0:0.3:1,muon:1:0:0.3:0,muon:1:0:0.3:1,adamw:1:2:0.3:0,adamw:1:2:0.3:1,"
        "adamw:0.1:0:0.3:0,adamw:0:0:0.3:0,adamw:1:0:0.2:0,adamw:1:0:0.4:0")
FIELDS = (("optimizer", str), ("weight_decay", float), ("grokfast_lamb", float), ("frac", float), ("seed", int))


def parse_runs(text: str) -> list:
    runs = []
    for part in text.split(","):
        values = part.split(":")
        if len(values) != len(FIELDS):
            raise ValueError(f"{part!r}: give optimizer:weight_decay:grokfast_lamb:frac:seed")
        run = {name: kind(v) for (name, kind), v in zip(FIELDS, values)}
        if run["optimizer"] not in OPTIMIZERS:
            raise ValueError(f"unknown optimizer {run['optimizer']!r}: use one of {', '.join(OPTIMIZERS)}")
        runs.append(run)
    return runs


def run_name(run: dict) -> str:
    fast = f"-grokfast{run['grokfast_lamb']:g}" if run["grokfast_lamb"] else ""
    return f"grokking-{run['optimizer']}{fast}-wd{run['weight_decay']:g}-frac{run['frac']:g}-s{run['seed']}"


def arm(run: dict) -> str:
    return run["optimizer"] + (" + Grokfast" if run["grokfast_lamb"] else "")


INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]  # validated slots 1-5, in run order


def plot(rows: list, histories: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("step", color=INK_2, fontsize=9)
    first, compare, other = axes
    main_frac = rows[0]["frac"] if rows else None

    def in_comparison(r):
        return r["weight_decay"] == 1 and r["frac"] == main_frac

    # left: the classic picture for the first run: training accuracy jumps long before test accuracy
    if rows:
        h = histories[rows[0]["name"]]
        steps = [x["step"] for x in h]
        first.plot(steps, [x["train_acc"] for x in h], color=COLORS[0], linewidth=2, label="train")
        first.plot(steps, [x["test_acc"] for x in h], color=COLORS[1], linewidth=2, label="test")
        first.set_title(f"{arm(rows[0])}, seed {rows[0]['seed']}: train and test accuracy", color=INK, fontsize=11,
                        loc="left")
    for ax in axes:
        ax.set_ylabel("test accuracy" if ax is not first else "accuracy", color=INK_2, fontsize=9)
        first.legend(frameon=False, fontsize=9, labelcolor=INK)
    first.set_ylabel("accuracy", color=INK_2, fontsize=9)

    # middle: test accuracy of each optimizer arm at weight decay 1 and the main fraction, every seed
    arms = list(dict.fromkeys(arm(r) for r in rows if in_comparison(r)))
    for r in rows:
        if in_comparison(r):
            lowest = min(x["seed"] for x in rows if in_comparison(x) and arm(x) == arm(r))
            h = histories[r["name"]]
            compare.plot([x["step"] for x in h], [x["test_acc"] for x in h], color=COLORS[arms.index(arm(r))],
                         linewidth=2, linestyle="-" if r["seed"] == lowest else (0, (4, 3)),
                         label=arm(r) if r["seed"] == lowest else None)
    compare.set_title("Test accuracy by optimizer (dashed: second seed)", color=INK, fontsize=11, loc="left")
    compare.legend(frameon=False, fontsize=9, labelcolor=INK)

    # right: AdamW with other weight decay or other fractions
    others = [r for r in rows if r["optimizer"] == "adamw" and not r["grokfast_lamb"] and not in_comparison(r)]
    for r, color in zip(others, COLORS[3:] + COLORS[:3]):
        h = histories[r["name"]]
        other.plot([x["step"] for x in h], [x["test_acc"] for x in h], color=color, linewidth=2,
                   label=f"wd {r['weight_decay']:g}, {r['frac']:g} of the table")
    other.set_title("AdamW: other weight decay or data", color=INK, fontsize=11, loc="left")
    if others:
        other.legend(frameon=False, fontsize=9, labelcolor=INK)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def summarize(run: dict, history: list) -> dict:
    """The run, when it memorised and generalised, and its lowest test accuracy from then on."""
    generalised = grokking.first_step(history, "test_acc", 0.99)
    after = [h["test_acc"] for h in history if generalised is not None and h["step"] >= generalised]
    return {**run, "name": run_name(run), "memorised_at": grokking.first_step(history, "train_acc", 0.99),
            "generalised_at": generalised, "min_test_acc_after": min(after) if after else None,
            "last_step": history[-1]["step"],
            "final_train_acc": history[-1]["train_acc"], "final_test_acc": history[-1]["test_acc"]}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=RUNS, help="optimizer:weight_decay:grokfast_lamb:frac:seed,...")
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--steps", type=int, default=3000, help="the most steps a run may take")
    ap.add_argument("--stop-after", type=int, default=500, help="steps to keep training after generalising")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)

    rows, histories = [], {}
    for run in parse_runs(args.runs):
        settings = {"p": args.p, "steps": args.steps, "lr": args.lr, "d_model": args.d_model, "n_head": args.n_head,
                    "eval_every": args.eval_every, "stop_after": args.stop_after, **run}
        name = run_name(run)

        def log(row, name=name):
            print(f"{name}  step {row['step']:6d}  train {row['train_acc']:.3f}  test {row['test_acc']:.3f}",
                  flush=True)
        history = cached(out / "results" / f"{name}.json", settings, lambda: grokking.train(**settings, log=log))
        histories[name] = history
        rows.append(summarize(run, history))
    summary = {"rows": rows, "settings": {k: v for k, v in vars(args).items() if k not in ("runs", "out_dir")}}
    (out / "results" / "grokking.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    plot(rows, histories, out / "docs" / "figures" / "grokking.png")
    for r in rows:
        print(f"{r['name']:>40}: memorised at {r['memorised_at']}, generalised at {r['generalised_at']}, "
              f"lowest test accuracy after {r['min_test_acc_after']}, final {r['final_test_acc']:.3f}")
    return summary


if __name__ == "__main__":
    main()
