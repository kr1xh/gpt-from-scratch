# gpt-from-scratch

A small language model stack written from scratch in NumPy, sized to run on a laptop CPU:

- an **autograd engine** (tensors, broadcasting, backward), checked against PyTorch
- a **GPT** that starts GPT-2 style and is upgraded to a modern block (RoPE, RMSNorm, SwiGLU, grouped-query attention, KV cache) and a Mixture-of-Experts layer
- optimizers up to **Muon**, plus quantization, speculative decoding and a browser demo
- a set of **measured experiments**, each answering one question in `REPORT.md`

**[Try it in the browser](https://kr1xh.github.io/gpt-from-scratch/):** the modern model from REPORT section 3, with int8 weights (838 KB), running in plain JavaScript.

All four planned releases are out (v0.1 to v0.4, see [releases](https://github.com/kr1xh/gpt-from-scratch/releases)). Each study answers its question in `REPORT.md`. The v1.0 write-up is next (#16).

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

[REPORT.md](REPORT.md) has the studies, one question per section. So far:
- Training on this engine follows PyTorch to within float32 rounding over 500 steps (float64 agrees to 10⁻¹⁵), at about 1.9× PyTorch's time per step (3.5× before two BLAS and GELU fixes).
- At equal compute, byte-level BPE with 512 ids reaches 2.37 validation bits per character, against 2.55 for characters. 1024 ids gave no further gain.
- At the same size and steps, the Llama-style block (RMSNorm, SwiGLU, RoPE, grouped-query attention) reaches 2.28 bits per character against 2.55 for the GPT-2 block, over 3 seeds each. RoPE alone gives three quarters of that and SwiGLU most of the rest. RMSNorm and GQA leave the score unchanged.
- Quantized after training, int8 weights (3.9× smaller) cost nothing measurable. 4-bit in groups of 32, with the embedding tables kept in int8, is 6.6 to 6.7× smaller and costs 0.007 bits per character on the modern block and 0.016 on GPT-2.
- The trained modern model has no induction heads. Seeing the same 64 characters just before doesn't help it predict them, so it isn't copying from its context at all.
- Training 3× longer (4500 steps) doesn't change that. The best prefix-matching score only falls, and the copy gain stays below zero at every checkpoint after step 0, while validation loss keeps improving to 2.15 bits per character.
- Muon trains the baseline to 2.215 bits per character against AdamW's 2.415, reaches the loss target in 306 steps against 532, and is the least sensitive to its learning rate. Each Muon step costs about 9% more. Plain SGD never reaches the target in 1500 steps.
- At equal active parameters per token, a mixture of 8 experts scores 2.259 bits per character against 2.277 for the dense MLP (2 seeds each). That gain is smaller than the seed noise. Without the load-balancing loss, one expert takes up to 47% of a layer's tokens.
- Grokking modular addition (mod 97, 30% of the table): Muon generalises at steps 350–400, against 1350 and more than 3000 for AdamW's two seeds. Grokfast made training unstable and slowed it down. Without strong weight decay, AdamW hadn't generalised by step 3000.
- Speculative decoding with a draft that has no network, just counts of what followed each 4-character context in the training text, generates 2.2–2.6× faster with exactly the target's output. Trained drafts reach 1.1–1.4×, because on this engine a small network costs a quarter to half of a target step.

## Roadmap

| Release | Contents |
|---|---|
| v0.1 Core | autograd engine, layers, SGD/Adam/AdamW, char and BPE tokenizers, GPT-2-style GPT; studies: engine vs PyTorch, char vs BPE |
| v0.2 Modern architecture | RoPE, RMSNorm, SwiGLU, GQA, KV cache; Muon; Mixture-of-Experts; a 1.9× faster engine |
| v0.3 Science of learning | grokking (AdamW, Muon, Grokfast); interpretability (induction heads, logit lens), also over a 3× longer run |
| v0.4 Fast inference | int8/4-bit quantization, speculative decoding (with an n-gram draft), browser demo |

## Credits

Written from the papers, not ported. Ideas and inspiration from:

- Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) and [nanoGPT](https://github.com/karpathy/nanoGPT); Keller Jordan's [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) and Muon write-up
- Vaswani et al., *Attention Is All You Need* (2017); Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019); Su et al., *RoFormer* (RoPE, 2021); Zhang and Sennrich, *RMSNorm* (2019); Shazeer, *GLU Variants Improve Transformer* (2020); Ainslie et al., *GQA* (2023)
- Fedus et al., *Switch Transformers* (2021); Power et al., *Grokking* (2022); Lee et al., *Grokfast* (2024); Tveit et al., *Muon Optimizer Accelerates Grokking* (2025); Thilak et al., *The Slingshot Mechanism* (2022); Olsson et al., *In-context Learning and Induction Heads* (2022); Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* (2023); He et al., *REST: Retrieval-Based Speculative Decoding* (2023)

TinyShakespeare is downloaded at run time and is not part of this repository.

## License

MIT
