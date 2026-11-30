# Report

Each section asks one question, describes the setup and gives the measured answer and its limits. Every number regenerates from a clean checkout with the command shown. Runs write their raw numbers to `results/`, which is gitignored; the figures are committed in `docs/figures/`.

Hardware for every run: a 4-core, 8-thread laptop CPU with 13.9 GB of RAM and no GPU.

Sections 1 and 2 were run at v0.1.0. Since then `scratchgpt.train` draws its batches from a random stream of their own, so the batch order no longer depends on the model, and rerunning section 2 gives slightly different numbers: the GPT-2 seed-0 run in section 3 is the same model and recipe as section 2's character run, and scores 2.523 against 2.554.


## Summary

| | Question | Answer |
|---|---|---|
| [1](#1-does-training-on-this-engine-follow-pytorch-and-how-much-slower-is-it) | Does training on this engine follow PyTorch? | Yes, to rounding: a loss gap near 1.5 × 10⁻⁷ in float32 and 10⁻¹⁵ in float64 over 500 steps. Each step now takes about 1.9× PyTorch's time. |
| [2](#2-at-equal-compute-which-tokenizer-predicts-tinyshakespeare-best) | Which tokenizer predicts best at equal compute? | BPE with 512 ids: 2.373 bits per character, against 2.554 for characters. |
| [3](#3-at-equal-size-and-steps-does-a-modern-block-beat-the-gpt-2-block-and-which-part-helps) | Does a Llama-style block beat GPT-2's? | Yes: 2.277 against 2.545 over 3 seeds. RoPE gives most of it, SwiGLU most of the rest, and RMSNorm and GQA change nothing. |
| [4](#4-how-small-can-the-weights-get-and-which-matrices-care) | How small can the weights get? | int8 is 3.9× smaller at no cost. 4-bit (int8 tables) is 6.6–6.7× smaller for +0.007 to +0.016 bits. |
| [5](#5-does-the-trained-model-have-induction-heads) | Does the model have induction heads? | No, and it doesn't copy from its context at all. |
| [6](#6-does-speculative-decoding-speed-up-generation-on-a-cpu-and-what-makes-a-good-draft) | Does speculative decoding pay off on a CPU? | Yes, with a draft that has no network: an n-gram table gives 2.2–2.6×, and trained drafts only 1.1–1.4×. |
| [7](#7-which-optimizer-trains-the-baseline-best-how-fast-and-how-picky-is-it-about-the-learning-rate) | Which optimizer trains best? | Muon: 2.215 bits against AdamW's 2.415, the target in 306 steps against 532, and the least sensitive to its learning rate. |
| [8](#8-at-equal-active-size-does-a-mixture-of-experts-beat-a-dense-mlp-and-does-it-keep-its-experts-busy) | Does a mixture of experts beat a dense MLP at equal active size? | Not measurably: 2.259 against 2.277 over 2 seeds, within the noise. The balancing loss keeps the experts in use. |
| [9](#9-when-does-a-transformer-grok-modular-addition-and-what-speeds-it-up) | What speeds up grokking? | Muon (generalised at steps 350–400, against 1350 and 3000+ for AdamW), more data, and strong weight decay. Grokfast slowed it down. |
| [10](#10-do-induction-heads-form-if-the-model-trains-longer) | Do induction heads form with 3× more training? | No. Copying never starts, while the loss keeps improving. |

---

## 1. Does training on this engine follow PyTorch, and how much slower is it?

`python -m experiments.engine_vs_torch` (needs the `[dev]` extra for torch; about 35 minutes)

**Setup.** Both engines train the baseline GPT for 500 steps:
- **Model:** 4 layers, 4 heads, width 128, a 128-character context, 0.82M parameters.
- **Same everything:** identical initial weights and the same TinyShakespeare batches in the same order (16 × 128 characters each).
- **Same recipe as `scratchgpt.train`:** AdamW with betas (0.9, 0.99) and weight decay 0.1 on matrices only; a 100-step warmup to lr 2e-3 with cosine decay to 2e-4; gradient clipping at 1.0.
- **Threads:** 4 BLAS threads for NumPy and 4 for PyTorch.
- **Implementations:** the PyTorch side uses torch's own layer norm, `scaled_dot_product_attention`, GELU and cross-entropy (`experiments/torch_gpt.py`), not a translation of this engine.
- **Control:** the whole comparison is repeated in float64.

![Training loss of both engines, and the gap between them in float32 and float64](docs/figures/engine_vs_torch.png)

| | float32 | float64 (control) |
|---|---|---|
| Largest loss gap in 500 steps | 7.2 × 10⁻⁷ | 1.3 × 10⁻¹⁵ |
| Mean gap, steps 0–99 | 1.5 × 10⁻⁷ | 2.5 × 10⁻¹⁶ |
| Mean gap, steps 400–499 | 1.6 × 10⁻⁷ | 2.3 × 10⁻¹⁶ |
| Steps where the two losses are bitwise equal | 42% | 50% |
| Loss at step 500, engine / PyTorch | 2.1289 / 2.1289 | 2.1289 / 2.1289 |
| Largest weight difference after 500 steps | 1.5 × 10⁻³ | 3.3 × 10⁻¹² |
| Median time per step, engine / PyTorch | 1131 / 319 ms | 1370 / 643 ms |
| Engine slowdown | 3.5× | 2.1× |

**Answer.**
- **The engine follows PyTorch to rounding error, and the error does not grow.** In float32 the loss gap stays around 1.5 × 10⁻⁷ from the first 100 steps to the last. That's just below float32's rounding size at this loss (ε × median loss ≈ 2.9 × 10⁻⁷).
- **The control confirms it's rounding.** In float64 the same comparison agrees to about 10⁻¹⁶, which is float64's rounding size (ε × median loss ≈ 5.3 × 10⁻¹⁶). If the two engines computed different maths, the gap would not shrink by nine orders of magnitude when the precision goes up.
- **It's 2 to 4 times slower than PyTorch on this CPU**, which is less than I expected from a pure-NumPy engine. The saved run measured 3.5× in float32. An earlier, interrupted run measured 993 against 428 ms per step (2.3×). Most of the engine's time goes to the same BLAS matrix products PyTorch uses. The rest is element-wise NumPy work that PyTorch fuses or runs in tighter kernels.
- **Update: now about 1.9× slower.** Two engine changes later halved the gap, and the loss results above don't depend on them. OpenBLAS ran one weight-gradient product, `x.T @ grad` for a 128 → 512 layer, up to 8× slower than the same product written as `(grad.T @ x).T`. GELU also made a temporary array for every operation in its formula. A rerun of this section's timing (40 steps on the same batches, twice before and twice after) gave 1184–1214 → 699–716 ms per float32 step against PyTorch's 377–382 ms. That's 3.1–3.2× before and 1.83–1.88× after; in float64 it went from 3.0–3.6× to 1.91–1.93×.

**One thing the loss hides.** The weights drift apart by up to 1.5 × 10⁻³, about 10,000 times the loss gap, while the loss curves stay identical. My explanation, not yet tested: Adam divides each update by the gradient's running size. Where a gradient component is near zero, rounding can flip its sign, and that weight then moves a full step (up to the learning rate, 2 × 10⁻³) in the other direction. Such weights barely affect the loss, which is why the curves don't separate. Testing it would mean saving per-step weight gaps and checking that the largest ones sit on near-zero gradients.

**Limits.**
- One seed, one machine and 500 steps.
- Times vary by about 30% between runs because the laptop runs other software. PyTorch's float32 time ranged from 319 to 428 ms between the two runs.
- My engine always ran before PyTorch, so any thermal throttling would count against mine.
- The engine's gradient clipping computes the norm in float64, while PyTorch uses float32. That's a tiny extra difference, and part of what the float32 gap measures.

---

## 2. At equal compute, which tokenizer predicts TinyShakespeare best?

`python -m experiments.char_vs_bpe` (about 1.5 hours; finished runs are skipped when rerun)

**Setup.** Four runs of `scratchgpt.train`, identical except for the tokenizer:
- **Tokenizers:** characters (65 ids), and byte-level BPE with 256, 512 and 1024 ids, trained on the training split only. BPE with 256 ids has no merges, since 256 ids are exactly the bytes, so it is a byte-level baseline.
- **Same compute:** the baseline model (4 layers, 4 heads, width 128, a 128-token context) for 1500 steps of 16 × 128 tokens, with the same recipe and seed. Only the embedding and its tied head grow with the vocabulary. That adds about 0.12M parameters at 1024 ids.
- **Score:** loss per token can't be compared across tokenizers, because a token is one character in one run and a few in another. Each model is scored on the whole validation split (111,540 characters) as the total loss in bits divided by the characters predicted, using `scratchgpt.evaluate.bits_per_byte`. TinyShakespeare is ASCII, so bytes are characters.

![Validation bits per character during training, and the final score of each tokenizer](docs/figures/char_vs_bpe.png)

| | char | BPE 256 | BPE 512 | BPE 1024 |
|---|---|---|---|---|
| **Validation bits per character** | 2.554 | 2.576 | **2.373** | 2.388 |
| Characters per token | 1.00 | 1.00 | 1.94 | 2.39 |
| Context, in characters | 128 | 128 | 248 | 306 |
| Passes over the training text | 3.1 | 3.1 | 5.9 | 7.3 |
| Parameters | 818,048 | 842,496 | 875,264 | 940,800 |
| Train/val gap at step 1500, bits per character (estimated) | 0.20 | 0.22 | 0.30 | 0.22 |
| Minutes | 24 | 21 | 21 | 24 |

**Answer.**
- **BPE with 512 ids wins.** It scores 2.373 bits per character, 0.18 bits (7%) below characters. Its curve sits below the character curve at every eval.
- **The win comes with more text per step.** Each BPE-512 token covers 1.94 characters, so at the same tokens per step the model sees about twice the text and about twice the context. At a fixed compute budget that is what a tokenizer buys, and this study doesn't try to separate the two.
- **1024 ids gave nothing over 512.** Tokens grow to 2.39 characters, but the score is 0.014 bits worse. Two possible reasons: each id gets fewer training examples, and the head has more ids to spread probability over. With one seed I can't tell that gap from noise.
- **Characters and raw bytes tie.** The byte model is 0.02 bits worse on the same sequences. It has 191 ids that never appear in the text, and the gap is again within what one seed can resolve.

**Limits.**
- One seed per tokenizer, one dataset and one model size. Section 3 measured the seed-to-seed spread of this exact setup at about 0.04 bits, so the 512 vs 1024 and char vs byte differences are noise.
- Equal compute isn't equal data. The BPE runs see up to 2.4 times as many characters and repeat the training text up to 7 times, and they overfit more (gap row). A longer or larger run could change the order.
- The left panel is an estimate: the loss on 20 sampled validation batches at each eval, converted with each tokenizer's average characters per token. The right panel and the table's first row are exact scores on the whole split.
- Each window of the evaluation starts with no context, so early predictions in a window are harder. Longer tokens make this cost slightly smaller for BPE.

---

## 3. At equal size and steps, does a modern block beat the GPT-2 block, and which part helps?

`python -m experiments.modern_block` (about 4 hours of compute; finished runs are reused when rerun)

**Setup.** Ten runs of `scratchgpt.train` on characters, all with the baseline recipe from section 2 (4 layers, 4 heads, width 128, a 128-character context, 1500 steps of 16 × 128 characters):
- **Variants:** the GPT-2 block; each modern part swapped in alone (RMSNorm for LayerNorm, a SwiGLU MLP for the GELU MLP, rotary position embeddings for the learned position table, grouped-query attention with 4 query heads sharing 2 key/value heads); and all four together, the Llama-style "modern" block.
- **Equal size:** every variant gets the MLP width that brings it to the GPT-2 model's 818,048 parameters (all within 0.03%). Parts that save parameters hand them back to the MLP: RoPE has no position table (MLP width 528 instead of 512), GQA halves the key/value projections (576), and SwiGLU's three matrices need a narrower hidden layer (341; 395 in the full modern block).
- **Noise:** GPT-2 and the modern block each run with seeds 0, 1 and 2. The other variants run once.
- **Score:** bits per character on the whole validation split, as in section 2.

![Validation bits per character during training for GPT-2 and the modern block, and the final score of every variant](docs/figures/modern_block.png)

| | Bits per character | vs GPT-2 mean | MLP width |
|---|---|---|---|
| GPT-2 (3 seeds) | 2.545 (2.523 to 2.561) | | 512 |
| + RMSNorm | 2.547 | +0.002 | 513 |
| + SwiGLU | 2.439 | −0.106 | 341 |
| + RoPE | 2.343 | −0.202 | 528 |
| + GQA (4 → 2 kv heads) | 2.548 | +0.003 | 576 |
| **Modern, all four (3 seeds)** | **2.277 (2.254 to 2.292)** | **−0.268** | 395 |

**Answer.**
- **The modern block wins clearly: 2.277 against 2.545 bits per character, 10.5% lower.** The worst modern seed is 0.23 bits better than the best GPT-2 seed, six times the spread within either group (0.038 bits for both). For seed 0, its curve sits below GPT-2's at every eval from step 250 on.
- **RoPE does most of it.** Alone it is worth 0.20 bits, three quarters of the full gain. With characters, where a word's spelling depends on the letters just before it, encoding relative rather than absolute position plausibly matters a lot, and the learned table it replaces has only 1500 steps to learn 128 positions.
- **SwiGLU is the second real gain, 0.11 bits**, even though its hidden layer is a third narrower to keep the size equal.
- **RMSNorm and GQA change nothing measurable here,** both inside the GPT-2 seed range. That is what they are for: RMSNorm is cheaper than LayerNorm and GQA shrinks the KV cache (by half here), both without costing quality. At this size neither saves noticeable time.
- **The parts add up to slightly less than their sum.** The four single-part changes total −0.30 bits; together they give −0.27. With one seed per single part, that difference is within noise.

**Limits.**
- One seed for each single-part variant. Their differences from GPT-2 under about 0.04 bits (RMSNorm, GQA) are not distinguishable from zero.
- One dataset, one size, one context length and 1500 steps. RoPE's advantage over a learned table may shrink in longer runs that give the table time to train.
- Equal parameters are not equal compute: SwiGLU has three MLP matrices instead of two and RoPE adds rotations, so the variants' FLOPs per step differ slightly. A separate benchmark measured a modern block with the default MLP width (0.73M parameters, so smaller than the one here) at 927 ms per training step against GPT-2's 1020 ms. The matched-size modern block wasn't timed separately, and the run times below can't settle it.
- The minutes recorded per run aren't comparable: the laptop ran other work, and modern seed 0 includes about five hours of sleep (its saved run shows 336 minutes).

---

## 4. How small can the weights get, and which matrices care?

`python -m experiments.quantization` (about 25 minutes; needs the two seed-0 checkpoints from section 3)

**Setup.** The GPT-2 block and the modern block from section 3 (seed 0 of each, 818k parameters) are scored on the whole validation split with their weights quantized after training, without retraining:
- **int8:** one scale per output channel, codes in [−127, 127].
- **int4-g32:** one scale per group of 32 inputs to an output, codes in [−7, 7], two codes per byte.
- **int4-channel:** 4-bit with one scale per output channel, the control that shows what the groups buy.
- **int4-g32 with int8 tables:** 4-bit everywhere except the embedding tables, which stay int8. I added this after the per-matrix results below pointed at the tables.
- **Throughout:** scales are stored as float16, rounded up so the largest weight always fits the largest code. Norm gains and biases stay float32. Sizes count every byte of codes, scales and float32 parameters (`scratchgpt.quant`).
- **Sensitivity:** each matrix alone is put in int4-g32, with everything else in float32.

![Rise in bits per character for each scheme, and for each matrix alone in 4-bit](docs/figures/quantization.png)

| | Size | GPT-2 block | Modern block |
|---|---|---|---|
| float32 | 3196 KB | 2.5228 | 2.2539 |
| int8 | 828 KB (3.9× smaller) | +0.0003 | +0.0000 |
| int4-g32 | 472 KB (6.8×) | +0.060 | +0.015 |
| int4-channel | 432 KB (7.4×) | +0.084 | +0.021 |
| **int4-g32, int8 tables** | **484 / 475 KB (6.6× / 6.7×)** | **+0.016** | **+0.007** |

Sizes are within 1 KB between the two models, except in the last row, where GPT-2 also keeps its position table in int8.

**Answer.**
- **int8 is free.** It costs at most 0.0003 bits per character, far inside the 0.04-bit seed spread from section 3.
- **4-bit costs something, and the token embedding is half of it.** Put alone in 4-bit, the embedding table raises the loss by 0.028 bits (GPT-2) and 0.007 (modern), 54% and 52% of the sum of all single-matrix rises. In GPT-2 the position table is next (0.009), then the first block's attention. Later blocks barely react.
- **So keep the tables in int8.** That adds 11 KB to GPT-2 and 4 KB to the modern block (1 to 2%). It removes three quarters of GPT-2's 4-bit loss and half of the modern block's, at 6.6 to 6.7× smaller than float32.
- **Groups of 32 are worth their scales.** One scale per channel saves 40 KB but costs 40% more loss in both models.
- **The modern block takes 4-bit four times better than GPT-2** (+0.015 against +0.060). Its embedding is less sensitive (0.007 against 0.028) and it has no position table. Every one of its block matrices rises by under 0.0013 bits. One seed each, so I can't yet say which part of the block makes the difference.
- **The rises nearly add up.** The single-matrix rises sum to 0.053 (GPT-2) and 0.014 (modern) against whole-model rises of 0.060 and 0.015, so the matrices hurt the model mostly independently.

**Limits.**
- One checkpoint per block and one small model. Quantization error matters differently at scale, where outlier features appear (Dettmers et al. 2022).
- The quantized weights are dequantized back to float32 for scoring, which measures the quality cost but not speed. NumPy has no int4 matrix product, so this engine gains nothing in time from it.
- Rounding to nearest only. Methods that correct the error against data (GPTQ, AWQ) would do better at 4-bit.
- Some single-matrix rises are negative (down to −0.0002): rounding error happens to help there. Rises under about 0.001 bits are that size, so they shouldn't be ranked against each other.

---

## 5. Does the trained model have induction heads?

`python -m experiments.interp --checkpoint models/modern_block-modern-s0.npz` (a few minutes)

**Setup.** The modern block from section 3 (seed 0; 4 layers of 4 heads) is probed with the tools in `scratchgpt.interp`, using 32 sequences per test:
- **Induction heads** (Olsson et al. 2022) complete [A][B] … [A] → [B]: from the current token they attend to the token after its previous occurrence. On 64 random characters repeated twice, a head's mean attention from each second-half position to that token is its prefix-matching score. A head that spread its attention evenly would score 0.0108.
- **Ablation:** the two top-scoring heads are zeroed, and as a control the two lowest-scoring ones. Each time the loss is measured on the repeated halves and on validation text.
- **Copying on real text:** random characters are far from anything the model saw, so a fairer test repeats a 64-character validation snippet. The snippet is scored in the same positions after itself and after a different snippet. Only copying from the context can make the first case easier.
- **Logit lens** (nostalgebraist 2020): the next-token loss read off the residual stream after the embedding and after each block, through the final norm and the tied head.

![Prefix-matching scores, the top head's attention, the ablation and the logit lens](docs/figures/interp.png)

| | nats per character |
|---|---|
| Random characters, first half / repeated second half | 8.34 / 8.43 |
| A text snippet after other text / after itself | 1.598 / 1.608 |
| Validation text | 1.552 |
| Ablating the top 2 heads (by prefix-matching): repeated half / text | +0.027 / +0.055 |
| Ablating the 2 lowest heads: repeated half / text | +0.189 / +0.118 |
| Logit lens: embedding, then after blocks 0 to 3 | 11.94, 2.96, 2.25, 1.88, 1.55 |

**Answer.**
- **No: this model has no induction heads, and it doesn't copy from its context at all.** The highest prefix-matching score is 0.0064 (layer 0, head 1), below the 0.0108 of evenly spread attention. The top head mostly attends to the last few positions.
- **Repetition doesn't help.** The repeated half of a random sequence is predicted no better than the first half (8.43 against 8.34 nats; a uniform guess would be 4.17). The same snippet of real text is predicted slightly worse after itself than after other text (1.608 against 1.598). The test I expected to show copying shows none.
- **So the ablation has nothing to find.** Removing the two "top" heads costs less than removing the two lowest-scoring ones (layer 3, heads 0 and 1). The prefix-matching ranking is noise here, and what those heads do for ordinary text matters more.
- **The logit lens shows where the prediction is built.** Straight from the embedding, the tied head predicts the current character again, which is worse than a uniform guess (11.9 nats). Block 0 removes most of that (down to 2.96). Each later block takes off another 0.3 to 0.7 nats.
- **Why no induction heads:** in Olsson et al. they form in a sudden phase change early in training. This run saw 3.1 million characters in 1500 steps. That may be too short, or copying 64 characters back may be worth too little in Shakespeare for a model this small to learn it. Training longer and tracking the copy gain would tell the two apart.

**Limits.**
- One checkpoint, 32 sequences per test, one sequence length (64 + 64).
- Ablation zeroes a head's output. It doesn't replace it with its mean output, which would disturb the model less.
- The prefix-matching score needs the repeat to start at a fixed offset. Copying from other distances isn't measured.

---

## 6. Does speculative decoding speed up generation on a CPU, and what makes a good draft?

`python -m experiments.speculative --target models/modern_block-modern-s0.npz` (about 15 minutes, drafts included; time it on an idle CPU)

**Setup.** The target is the modern block from section 3 (seed 0, 818k parameters). Each round, a draft proposes k characters and the target checks them all in one cached pass. Rejections are resampled as in Leviathan et al. 2023 (`scratchgpt.speculative`), so the output has exactly the target's distribution. Three drafts, all with the target's tokenizer:
- **tiny:** a trained modern block with 1 layer, width 32 and 15k parameters
- **small:** a trained modern block with 2 layers, width 64 and 104k parameters
- **n-gram:** no network at all, just counts of which character followed each context of up to 4 characters in the training split. It reads the longest context it has seen, smoothed as (count + 0.1) / (total + 0.1 V), a table of 61k contexts (`NGramDraft`). This is the datastore-draft idea of REST (He et al. 2023) in its simplest form. Order 5 was chosen by validation loss before any timing.

Four 16-character validation prompts are each continued by 112 characters, at k = 1 to 8, greedy and sampled at temperature 1. Wall-clock time is the fastest of 3 repeats, against the target generating alone with its KV cache. The draft's cost c is its own generation time over the target's.

![Acceptance and speed-up against k for the three drafts](docs/figures/speculative.png)

| Draft | Validation bits per character | Cost per token, c | Best speed-up, greedy | Best speed-up, sampled |
|---|---|---|---|---|
| tiny (15k parameters) | 2.97 | 0.25 | 1.18 (k = 3) | 1.29 (k = 4) |
| small (104k parameters) | 2.52 | 0.43 | 1.39 (k = 4) | 1.26 (k = 3) |
| n-gram (61k contexts) | 2.51 | 0.027 | 2.56 (k = 6) | 2.44 (k = 8) |

**Answer.**
- **Yes, and the best draft has no network.** The n-gram table generates 2.2 to 2.6 times faster than the target alone from k = 3 on. The trained drafts reach 1.1 to 1.4 times at best. Every greedy run produced exactly the target's own output.
- **The draft's cost decides it, not its quality.** The n-gram table predicts the text as well as the 104k-parameter draft (2.51 against 2.52 bits). It is accepted a little less often (0.38–0.44 against 0.54–0.61 at k = 4). A dictionary lookup costs 3% of a target step, while a 2-layer network costs 43%. In this engine a decoding step is mostly fixed overhead per call: each layer runs a few dozen small NumPy operations on vectors of 32 to 128 numbers, and their fixed cost doesn't shrink with the width. So a network 8 times smaller is nowhere near 8 times cheaper.
- **Acceptance falls with k, as it should.** It falls from 0.6–0.7 at k = 1 to 0.2–0.4 at k = 8. Each extra proposal has to survive all the earlier ones. With a near-free draft, long proposals still pay off. With the trained drafts the gain peaks at k = 3 or 4, then shrinks.
- **The formula underestimates the gain at large k.** The prediction, (1 − α^(k+1)) / ((1 − α)(k c + 1)), counts model calls only. It is close at k = 1 and 2. From k = 3 on, measured speed-ups beat it by 1.2 to 3.1×, for example 2.56 against a predicted 1.26 for the n-gram at k = 6. My explanation, not yet tested: the plain loop also pays per token for a full sort, a softmax and a sample, while the speculative loop scores k + 1 positions per round with one call. Profiling the two loops per token would check it.

**A timing lesson.** The first run of this study, overnight, measured a slowdown in every setting (0.14 to 0.69×). It also measured the drafts' costs at 0.57 and 1.01. Something else was using the CPU during it. The run above paused the other trainings for its 15 minutes. Wall-clock results on a shared laptop are only as good as the quietest minutes they were measured in.

**Limits.**
- One target, four prompts of 112 characters, one timing run (the best of 3 repeats). The curves are noisy at the level of ±0.2× between neighbouring k.
- The n-gram draft works because the target is character-level and its training text is at hand. With large vocabularies, longer contexts get sparse, which is why REST retrieves from a datastore instead.
- Times are for this NumPy engine on a 4-core CPU. On a GPU, where a forward pass costs about the same for k tokens as for one, the trade-offs differ.

---

## 7. Which optimizer trains the baseline best, how fast, and how picky is it about the learning rate?

`python -m experiments.optimizers` (about 7 hours on a 4-core CPU: run it overnight)

**Setup.**
- Each optimizer trains the GPT-2-style baseline from section 2 (0.82M parameters, 1500 steps of 16 × 128 characters).
- Only the optimizer and its peak learning rate change. Warmup, cosine schedule, clipping, batches and seed are the same for every run.
- Each optimizer gets 4 to 6 learning rates, each double or triple the last, from its usual range upward. Grids were extended upward wherever the best rate sat at the top.
- **Muon** (Jordan et al. 2024) orthogonalises the momentum of each hidden weight matrix with 5 Newton–Schulz steps. Its update is scaled by 0.2 · √max(rows, cols), so it is about the size of an AdamW update (Liu et al. 2025) and one learning rate serves both. The embedding table and the vectors in Muon's runs use AdamW.
- **Weight decay** of 0.1 is decoupled, so AdamW and Muon get it. SGD, momentum and Adam get none, because 0.1 added to their gradients would be a different and much stronger regulariser.
- **Scores:** validation bits per character on the whole split. Steps to target counts the steps until a 50-step running mean of the training loss drops below 2.75 bits. Spread is the range of final scores across an optimizer's learning rates.

![Final score against learning rate, and the training loss of each optimizer's best run](docs/figures/optimizers.png)

| Optimizer | Learning rates | Best lr | Best bits per character | Steps to 2.75 bits | Spread over lrs |
|---|---|---|---|---|---|
| SGD | 0.1 – 3 | 1 | 3.347 | never | 0.26 |
| Nesterov momentum | 0.03 – 1 | 0.3 | 2.732 | 1079 | 0.59 |
| Adam | 1e-3 – 8e-3 | 4e-3 | 2.417 | 525 | 0.26 |
| AdamW | 1e-3 – 8e-3 | 4e-3 | 2.415 | 532 | 0.27 |
| Muon | 1e-3 – 3.2e-2 | 8e-3 | **2.215** | **306** | 0.23 |

**Answer.**
- **Muon wins by a wide margin.** At its best rate, 8e-3, it reaches 2.215 bits per character, 0.20 better than AdamW's best (2.415) and five times the seed spread measured in section 3. It brings the training loss under 2.75 bits in 306 steps against AdamW's 532. It is also the least picky. From 4e-3 to 1.6e-2 its score moves by less than 0.01 bits, and its whole 32× range spans 0.23 bits, less than AdamW's 0.27 over 8×. Its best rate is twice AdamW's. The first pass found it at the top of the grid (8e-3), so 1.6e-2 and 3.2e-2 were added, and both are worse (2.222 and 2.276).
- **It costs little per step.** Measured interleaved with AdamW on the same batch: Muon's optimizer step takes 139 ms against AdamW's 14 ms, next to 1.37 s for the forward and backward pass. Each step is about 9% slower, so Muon still gets under the target about 1.6× sooner in wall-clock time.
- **Adam and AdamW tie.** 2.417 against 2.415, and they are within 0.03 of each other at every learning rate. At 1500 steps, weight decay of 0.1 makes no difference.
- **The baseline's own learning rate was too low.** `train.py` defaults to 2e-3, which scores 2.523 here. That matches section 3's three GPT-2 seeds (2.523–2.561), as a check that this study reproduces the baseline. AdamW at 4e-3 is 0.11 bits better. Sections 2 and 3 compared models at the same 2e-3, so their comparisons are fair, but the absolute numbers are not each model's best.
- **SGD is out of its depth.** Plain SGD never brings the training loss under 2.75 bits in 1500 steps at any learning rate. Momentum gets there only at its two highest rates, and it is the most sensitive to the rate (a 0.59-bit spread).

**Limits.**
- One seed per run. The 0.04-bit seed spread measured in section 3 is far smaller than the gaps between optimizers, but not between Adam and AdamW.
- One model size and one length of training. Whether the gap holds for larger models or longer runs isn't tested here.
- Muon's own settings (momentum 0.95, 5 Newton–Schulz steps) and AdamW's betas were not tuned.
- The minutes each run took aren't comparable: the laptop ran other work and slept during some runs. Per-step costs come from the separate interleaved measurement.

---

## 8. At equal active size, does a mixture of experts beat a dense MLP, and does it keep its experts busy?

`python -m experiments.moe` (about 2.5 hours on a 4-core CPU)

**Setup.**
- All runs use the modern block from section 3 (RMSNorm, SwiGLU, RoPE, grouped-query attention) and the same recipe: 4 layers, width 128, 1500 steps of 16 × 128 characters.
- Only the MLP changes:
  - **dense:** one SwiGLU of width 344
  - **moe-4 / moe-8:** a router sends each token to its top 2 of 4 or 8 SwiGLU experts of width 172, weighted by a softmax over its two router scores, as in Mixtral (`nn.MoE`). Every token passes through the same number of MLP weights as in the dense model; the mixtures only hold more of them in total.
  - **moe-4-noaux:** moe-4 without the Switch load-balancing loss (Fedus et al. 2021), which is otherwise added with weight 0.01.
- Dense and moe-8, the pair the answer rests on, are repeated over 2 seeds.
- **Load imbalance:** at each eval, the busiest expert's share of a validation batch's assignments divided by its fair share 1/E, in the worst layer. 1 is perfectly even.

![Final scores (seed 0), and the load imbalance of the worst layer during training](docs/figures/moe.png)

| Variant | Parameters | Active MLP width per token | Bits per character (per seed) | Worst-layer imbalance at the end |
|---|---|---|---|---|
| dense | 739k | 344 | 2.276 / 2.278 (mean 2.277) | — |
| moe-4 | 1.27M | 2 × 172 | 2.259 | 1.07 |
| moe-8 | 2.34M | 2 × 172 | 2.250 / 2.268 (mean 2.259) | 1.19 |
| moe-4, no balancing loss | 1.27M | 2 × 172 | 2.277 | 1.88 |

**Answer.**
- **At most a small gain.** Over two seeds, moe-8 averages 2.259 bits per character against dense's 2.277, a gain of 0.018 bits. Both moe-8 seeds (2.250, 2.268) beat both dense seeds (2.276, 2.278). But the gain is half the 0.038-bit spread across seeds of the modern block in section 3, so two seeds can't confirm it.
- **Doubling the experts adds little.** moe-4 (one seed) scores 2.259, the same as moe-8's mean, with half the expert weights. At this size, holding more MLP weights a token never reads buys little.
- **The balancing loss does its job.** With it, the worst layer ends at an imbalance of 1.07 with 4 experts and 1.19 with 8. moe-8 starts badly balanced (2.3 at step 0) and evens out over training.
- **Without the balancing loss the experts drift apart.** Imbalance reaches 1.88: in one layer one expert gets 47% of the assignments and another 10%, and in another one gets 6.5%. Its score (2.277) loses the mixture's small gain, and is level with dense.

**Limits.**
- 2 seeds for dense and moe-8, one for the others.
- A small model and a short run. Mixtures are meant to pay off at scale, where their extra parameters cost memory but no extra compute per token. Here compute per token is equal, but this engine computes every expert's matmul for its tokens one expert at a time, so the mixtures are not faster.
- One balancing weight (0.01) and one top-k (2).

---

## 9. When does a transformer grok modular addition, and what speeds it up?

`python -m experiments.grokking` (about 3 hours on a 4-core CPU)

**Setup.**
- **The task** (Power et al. 2022): learn a + b mod 97 from part of the 97 × 97 table. The model reads "a b =" and predicts the sum at "=". It is a 1-layer GPT-2 block of width 128 with 4 heads (`scratchgpt.grokking`).
- **Training** is full batch at a constant learning rate of 1e-3 after a 10-step warmup.
- **Memorised** means 99% training accuracy, and **generalised** means 99% test accuracy, on the pairs never trained on.
- **Each run stops** 500 steps after it generalises, or at 3000 steps. The extra 500 steps check that the solution holds: in some settings, Muon-trained transformers on (a + b) mod 113 grok and then lose it again (arXiv:2608.07436).
- **Three arms** at 30% of the table with weight decay 1, two seeds each:
  - AdamW
  - Muon. Tveit et al. 2025 found that Muon groks earlier than AdamW.
  - AdamW with Grokfast-EMA (Lee et al. 2024). It adds 2× an exponential moving average (α = 0.98) of each gradient before the step, and reports grokking up to 50× faster.
- **AdamW alone** also runs with less weight decay (0.1 and 0) and on 20% and 40% of the table, one seed each.
- A pilot first found that at 40% of the table AdamW generalises almost as soon as it memorises, so the arms use 30%.

![Train and test accuracy of one AdamW run, test accuracy of each optimizer, and AdamW with other decay or data](docs/figures/grokking.png)

| Run (30% of the table, weight decay 1 unless stated) | Memorised at step | Generalised at step | Lowest test accuracy afterwards |
|---|---|---|---|
| AdamW, seed 0 | 100 | 1350 | 0.991 |
| AdamW, seed 1 | 100 | not by 3000 (0.975 at the end) | — |
| **Muon, seed 0** | 100 | **400** | 0.998 |
| **Muon, seed 1** | 100 | **350** | 0.997 |
| AdamW + Grokfast, seed 0 | 200 | 1900 | 0.991 |
| AdamW + Grokfast, seed 1 | 150 | 2650 | 0.992 |
| AdamW, weight decay 0.1 | 100 | not by 3000 (0.717) | — |
| AdamW, weight decay 0 | 100 | not by 3000 (0.523) | — |
| AdamW, 20% of the table | 100 | not by 3000 (0.139) | — |
| AdamW, 40% of the table | 100 | 300 | 0.991 |

**Answer.**
- **The delayed jump is there, and less data delays it more.** Every run memorises its training pairs by step 100 to 200.
  - With 40% of the table, AdamW generalises 200 steps later.
  - With 30%, test accuracy sits at 0.30 to 0.37 for hundreds of steps and then jumps: generalised at step 1350 for seed 0, and not yet by step 3000 for seed 1 (0.975).
  - With 20%, it is still at 0.14 after 3000 steps.
- **Muon groks 3.4 to more than 8 times sooner than AdamW.** Both Muon seeds generalise (steps 400 and 350) before either AdamW seed (1350, and later than 3000). That is the direction Tveit et al. 2025 report. In the 500 steps after, Muon's test accuracy never fell below 0.997. The collapse seen at p = 113 (arXiv:2608.07436) didn't appear within that window here.
- **Grokfast slowed grokking down here and made training unstable.**
  - Both runs generalised later than AdamW's seed 0 (steps 1900 and 2650).
  - After memorising, their training accuracy collapsed: to 0.14 at step 750 (seed 0) and to 0.47 at step 1800 (seed 1). It then recovered, and test accuracy began its climb right after.
  - Those spikes look like the "slingshot" of Thilak et al. 2022, who tie loss spikes in adaptive optimizers to grokking. Here they come with a slower, not faster, generalisation.
  - Lee et al.'s 50× was measured in a different setup. This one already has strong weight decay.
- **Weight decay matters within this budget.** With decay 0.1 or 0, AdamW memorises just as fast but reaches only 0.72 and 0.52 test accuracy by step 3000. Both were still climbing in steps (around steps 2000 and 2600), so they might grok later.

**Limits.**
- One task, one model size, one learning rate. Two seeds per arm, one for the decay and data runs. AdamW's two seeds differ by more than 1650 steps, so the arms' gaps are firm only where both seeds agree (Muon against the others).
- Runs stop 500 steps after generalising. A collapse later than that would be missed.
- Grokfast was run at its paper's EMA settings only (α = 0.98, λ = 2), with AdamW. Other settings, or the moving-window variant, may behave differently.
- Muon here orthogonalises the 2-D hidden matrices (attention and MLP). The embeddings stay on AdamW.

---

## 10. Do induction heads form if the model trains longer?

`python -m scratchgpt.train --name interp-long --norm rms --mlp swiglu --pos rope --n-kv-head 2 --mlp-hidden 395 --steps 4500 --keep-checkpoints`, then `python -m experiments.induction_over_training --run interp-long` (about 1.5 hours)

**Setup.**
- **The question.** Section 5 found no induction heads after 1500 steps, and two explanations fit:
  1. the run was too short, since induction heads appear in a sudden phase change (Olsson et al. 2022)
  2. copying from the context is worth too little in Shakespeare for a model this small
- **The run.** The same modern model and recipe, trained 3 times longer: 4500 steps, 9.2M characters. The cosine schedule is stretched to 4500 steps, and a checkpoint is kept at each of the 19 evals.
- **Each checkpoint gets section 5's probes on 32 sequences:**
  - the top prefix-matching score of any head
  - the **repeat gain:** loss on the first half of a random sequence minus the repeated half
  - the **copy gain:** a real-text snippet's loss after other text minus after itself, in the same positions
  - Copying from the context makes both gains positive.

![Top prefix-matching score, repeat and copy gains, and the loss, at every checkpoint](docs/figures/induction_over_training.png)

| Step | 0 | 750 | 1500 | 3000 | 4499 |
|---|---|---|---|---|---|
| Top prefix-matching score (even attention: 0.0108) | 0.0108 | 0.0089 | 0.0065 | 0.0064 | 0.0060 |
| Copy gain on real text (nats) | +0.009 | −0.002 | −0.014 | −0.004 | −0.013 |
| Repeat gain on random tokens (nats) | −0.015 | −0.094 | −0.051 | −0.078 | −0.075 |
| Validation loss (nats per character) | 4.218 | 1.723 | 1.605 | 1.510 | 1.482 |

**Answer.**
- **No phase change, and nothing moving towards one.** In 4500 steps:
  - The top prefix-matching score only falls, from the even-attention value at initialisation to 0.0060.
  - The copy gain never turns positive after step 0. It stays between −0.025 and 0.
  - The repeat gain gets more negative, from −0.015 at initialisation to between −0.03 and −0.10, so a repeated random half gets harder, not easier, as training goes on.
  - The loss falls smoothly, with no bump, while the model keeps improving: 2.152 validation bits per character at the end, against 2.254 for the 1500-step model of section 3.
- **So the data favour the second explanation for this model and data.** Three times more training made the model better at Shakespeare and no better at copying. Its attention moves away from the earlier copy, not towards it.
- **It can't rule out the first at a much larger scale.** Olsson et al.'s phase changes came after far more tokens than 9.2M characters, in models trained on much more varied text. Shakespeare repeats few 64-character passages, so copying earns little here. A dataset with more repetition would be the test of that.

**Limits.**
- One run, one seed, and a schedule stretched to the longer run, so the 1500-step checkpoint is not the section-3 model.
- 32 sequences per probe. The gains wobble by about ±0.02 nats between neighbouring checkpoints, which is noise at that sample size.
- The probes repeat at a fixed distance of 64 characters. Shorter-range copying isn't measured.
