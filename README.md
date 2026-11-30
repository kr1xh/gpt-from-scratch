# gpt-from-scratch

[![ci](https://github.com/kr1xh/gpt-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/kr1xh/gpt-from-scratch/actions/workflows/ci.yml) [![release](https://img.shields.io/github/v/release/kr1xh/gpt-from-scratch)](https://github.com/kr1xh/gpt-from-scratch/releases) [![demo](https://img.shields.io/badge/demo-live-1baf7a)](https://kr1xh.github.io/gpt-from-scratch/) [![license](https://img.shields.io/github/license/kr1xh/gpt-from-scratch)](LICENSE)

A small language model stack written from scratch in NumPy, sized to run on a laptop CPU:

- an **autograd engine** (tensors, broadcasting, backward), checked against PyTorch
- a **GPT** that starts GPT-2 style and is upgraded to a modern block (RoPE, RMSNorm, SwiGLU, grouped-query attention, KV cache) and a Mixture-of-Experts layer
- optimizers up to **Muon**, plus quantization, speculative decoding and a browser demo
- a set of **measured experiments**, each answering one question in `REPORT.md`

**[Try it in the browser](https://kr1xh.github.io/gpt-from-scratch/):** the modern model from REPORT section 3, with int8 weights (838 KB), running in plain JavaScript.

Complete as of v1.0.0 ([releases](https://github.com/kr1xh/gpt-from-scratch/releases)): ten studies, each answering one question in `REPORT.md`.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest -q
```

`src/` depends only on NumPy. PyTorch is installed for the tests, which use it as the reference answer.

## Train and sample

```bash
python -m scratchgpt.train --name baseline      # downloads TinyShakespeare into data/ on first run
python -m scratchgpt.sample --checkpoint models/baseline.npz --prompt "ROMEO:" --tokens 300 --top-k 10
```

The baseline is a GPT-2-style model with 4 layers, 4 heads, width 128 and a 128-character context (0.82M parameters). It trains for 1500 steps of 16 × 128 characters. `train.py` writes `results/<name>.json`, which records the config, the loss at every step and the train/val loss at each eval. It also writes `models/<name>.npz`, updated at every eval. Run `python -m scratchgpt.train --help` for the other settings.

On a 4-core laptop CPU the baseline took 34 minutes. Validation loss fell from 4.15 to 1.757 nats per character (2.54 bits), and the samples read like this:

```
ROMEO:
I am, sitlat thou had they? so are out pits, and those
To am and hop to yourst them spratse truestion: but,
That thus, for her.

MERDIONE:
Sir, well.
```

The speaker names, line breaks and most of the words are already in place. The later releases try to beat this number at the same budget.

## Browser demo

`web/` is a static page with no build step. `web/model.js` reimplements the GPT's forward pass (both blocks, the KV cache) for inference, and a test runs it under node against the Python model on the same int8 weights, within 10⁻⁴ per logit. To export another char-level checkpoint and serve it locally:

```bash
python -m scratchgpt.export models/modern_block-modern-s0.npz web/weights
python -m http.server --directory web 8000     # then open http://localhost:8000
```

## Results

Each row is one study in [REPORT.md](REPORT.md), with its setup, the full numbers and their limits. Scores are validation bits per character on TinyShakespeare (lower is better).

| | Question | Answer |
|---|---|---|
| [1](REPORT.md#1-does-training-on-this-engine-follow-pytorch-and-how-much-slower-is-it) | Does training on this engine follow PyTorch? | Yes, to rounding: a loss gap near 1.5 × 10⁻⁷ in float32 and 10⁻¹⁵ in float64 over 500 steps. Each step now takes about 1.9× PyTorch's time. |
| [2](REPORT.md#2-at-equal-compute-which-tokenizer-predicts-tinyshakespeare-best) | Which tokenizer predicts best at equal compute? | BPE with 512 ids: 2.373 bits per character, against 2.554 for characters. |
| [3](REPORT.md#3-at-equal-size-and-steps-does-a-modern-block-beat-the-gpt-2-block-and-which-part-helps) | Does a Llama-style block beat GPT-2's? | Yes: 2.277 against 2.545 over 3 seeds. RoPE gives most of it, SwiGLU most of the rest, and RMSNorm and GQA change nothing. |
| [4](REPORT.md#4-how-small-can-the-weights-get-and-which-matrices-care) | How small can the weights get? | int8 is 3.9× smaller at no cost. 4-bit (int8 tables) is 6.6–6.7× smaller for +0.007 to +0.016 bits. |
| [5](REPORT.md#5-does-the-trained-model-have-induction-heads) | Does the model have induction heads? | No, and it doesn't copy from its context at all. |
| [6](REPORT.md#6-does-speculative-decoding-speed-up-generation-on-a-cpu-and-what-makes-a-good-draft) | Does speculative decoding pay off on a CPU? | Yes, with a draft that has no network: an n-gram table gives 2.2–2.6×, and trained drafts only 1.1–1.4×. |
| [7](REPORT.md#7-which-optimizer-trains-the-baseline-best-how-fast-and-how-picky-is-it-about-the-learning-rate) | Which optimizer trains best? | Muon: 2.215 bits against AdamW's 2.415, the target in 306 steps against 532, and the least sensitive to its learning rate. |
| [8](REPORT.md#8-at-equal-active-size-does-a-mixture-of-experts-beat-a-dense-mlp-and-does-it-keep-its-experts-busy) | Does a mixture of experts beat a dense MLP at equal active size? | Not measurably: 2.259 against 2.277 over 2 seeds, within the noise. The balancing loss keeps the experts in use. |
| [9](REPORT.md#9-when-does-a-transformer-grok-modular-addition-and-what-speeds-it-up) | What speeds up grokking? | Muon (generalised at steps 350–400, against 1350 and 3000+ for AdamW), more data, and strong weight decay. Grokfast slowed it down. |
| [10](REPORT.md#10-do-induction-heads-form-if-the-model-trains-longer) | Do induction heads form with 3× more training? | No. Copying never starts, while the loss keeps improving. |

## Roadmap

| Release | Contents |
|---|---|
| v0.1 Core | autograd engine, layers, SGD/Adam/AdamW, char and BPE tokenizers, GPT-2-style GPT; studies: engine vs PyTorch, char vs BPE |
| v0.2 Modern architecture | RoPE, RMSNorm, SwiGLU, GQA, KV cache; Muon; Mixture-of-Experts; a 1.9× faster engine |
| v0.3 Science of learning | grokking (AdamW, Muon, Grokfast); interpretability (induction heads, logit lens), also over a 3× longer run |
| v0.4 Fast inference | int8/4-bit quantization, speculative decoding (with an n-gram draft), browser demo |
| v1.0 Write-up | a summary of all ten studies in the REPORT and README |

## Papers behind it

Everything here was written from 18 papers and one write-up, not ported from other code. Where a paper makes a claim, a study re-measures it at this scale, and the last column says what came out. Some claims held up here and some didn't.

**Architecture**

| Paper | What we took from it | What we found | Where |
|---|---|---|---|
| Vaswani et al. 2017, [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) | causal multi-head attention and the transformer block | the engine's GPT matches a PyTorch reference to float rounding | `nn.CausalSelfAttention`, `nn.Block`, [§1] |
| Radford et al. 2019, [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2) | the pre-norm baseline block, a learned position table, a tied output head, byte-level BPE | BPE-512 beats characters, 2.373 against 2.554 bits per character | `nn.GPT`, `tokenizers.BPETokenizer`, [§2] |
| Su et al. 2021, [*RoFormer*](https://arxiv.org/abs/2104.09864) | rotary position embeddings | the biggest single gain, 0.20 bits, three quarters of the modern block's | `functional.rope`, [§3] |
| Shazeer 2020, [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202) | the SwiGLU MLP | the second gain, 0.11 bits, at equal parameters | `nn.SwiGLU`, [§3] |
| Zhang and Sennrich 2019, [*Root Mean Square Layer Normalization*](https://arxiv.org/abs/1910.07467) | RMSNorm | no measurable change | `nn.RMSNorm`, [§3] |
| Ainslie et al. 2023, [*GQA*](https://arxiv.org/abs/2305.13245) | grouped-query attention, 4 query heads sharing 2 key/value heads | no measurable change, with half the key/value weights | `nn.CausalSelfAttention`, [§3] |

**Training**

| Paper | What we took from it | What we found | Where |
|---|---|---|---|
| Jordan et al. 2024, [Muon write-up](https://kellerjordan.github.io/posts/muon/) | the Newton–Schulz orthogonalised momentum update | Muon beats AdamW, 2.215 against 2.415 bits, in 58% of the steps | `optim.Muon`, [§7] |
| Liu et al. 2025, [*Muon is Scalable for LLM Training*](https://arxiv.org/abs/2502.16982) | scaling Muon's update to the size of an AdamW update | one learning rate serves both optimizers | `optim.Muon`, [§7] |
| Fedus et al. 2021, [*Switch Transformers*](https://arxiv.org/abs/2101.03961) | the load-balancing loss for a mixture of experts | without it one expert takes 47% of the tokens and the mixture's small gain is lost | `nn.MoE`, [§8] |
| Jiang et al. 2024, [*Mixtral of Experts*](https://arxiv.org/abs/2401.04088) | top-2 routing weighted by a softmax over the two router scores | at equal active size, at most 0.018 bits better than dense, which two seeds can't confirm | `nn.MoE`, [§8] |

**Grokking**

| Paper | What we took from it | What we found | Where |
|---|---|---|---|
| Power et al. 2022, [*Grokking*](https://arxiv.org/abs/2201.02177) | the modular-addition task and the delayed jump to generalisation | reproduced at p = 97; more data and strong weight decay make it come sooner | `grokking`, [§9] |
| Tveit et al. 2025, [*Muon Optimizer Accelerates Grokking*](https://arxiv.org/abs/2504.16041) | the claim that Muon groks sooner than AdamW | confirmed: 3.4 to more than 8 times sooner | [§9] |
| Lee et al. 2024, [*Grokfast*](https://arxiv.org/abs/2405.20233) | the gradient EMA filter, reported to grok up to 50× faster | not confirmed: it slowed grokking here, where weight decay is already strong | `grokking.GrokfastEMA`, [§9] |
| Thilak et al. 2022, [*The Slingshot Mechanism*](https://arxiv.org/abs/2206.04817) | loss spikes in adaptive optimizers tied to grokking | Grokfast runs show such spikes, but with slower generalisation | [§9] |
| Janati et al. 2026, [*Post-Grokking Collapse … in Muon-Trained Transformers*](https://arxiv.org/abs/2608.07436) | the warning that Muon can grok and then lose it | every run trains 500 steps past grokking; no collapse appeared in that window | [§9] |

**Interpretability and inference**

| Paper | What we took from it | What we found | Where |
|---|---|---|---|
| Olsson et al. 2022, [*In-context Learning and Induction Heads*](https://arxiv.org/abs/2209.11895) | the prefix-matching score that finds induction heads | none formed, even with 3× the training; the model never copies from its context | `interp.prefix_matching_scores`, [§5], [§10] |
| Leviathan et al. 2023, [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) | rejection sampling that keeps the target's exact distribution | trained drafts give 1.1–1.4× | `speculative`, [§6] |
| He et al. 2023, [*REST*](https://arxiv.org/abs/2311.08252) | a draft built from a datastore instead of a network | an n-gram count table is the best draft, 2.2–2.6× | `speculative.NGramDraft`, [§6] |
| Dettmers et al. 2022, [*LLM.int8()*](https://arxiv.org/abs/2208.07339) | the outlier features that make int8 hard at scale | at this size int8 costs nothing; 4-bit is 6.6–6.7× smaller for under 0.02 bits | `quant`, [§4] |

[§1]: REPORT.md#1-does-training-on-this-engine-follow-pytorch-and-how-much-slower-is-it
[§2]: REPORT.md#2-at-equal-compute-which-tokenizer-predicts-tinyshakespeare-best
[§3]: REPORT.md#3-at-equal-size-and-steps-does-a-modern-block-beat-the-gpt-2-block-and-which-part-helps
[§4]: REPORT.md#4-how-small-can-the-weights-get-and-which-matrices-care
[§5]: REPORT.md#5-does-the-trained-model-have-induction-heads
[§6]: REPORT.md#6-does-speculative-decoding-speed-up-generation-on-a-cpu-and-what-makes-a-good-draft
[§7]: REPORT.md#7-which-optimizer-trains-the-baseline-best-how-fast-and-how-picky-is-it-about-the-learning-rate
[§8]: REPORT.md#8-at-equal-active-size-does-a-mixture-of-experts-beat-a-dense-mlp-and-does-it-keep-its-experts-busy
[§9]: REPORT.md#9-when-does-a-transformer-grok-modular-addition-and-what-speeds-it-up
[§10]: REPORT.md#10-do-induction-heads-form-if-the-model-trains-longer

## Credits

Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) and [nanoGPT](https://github.com/karpathy/nanoGPT), and Keller Jordan's [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt), were the inspiration for the engine and the training recipe.

TinyShakespeare is downloaded at run time and is not part of this repository.

## License

MIT
