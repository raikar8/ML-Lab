---
title: Train a small LLM — data, init, optimiser, loop, evaluation, fair comparisons, scaling and debugging
goal: Train the `tiny_tf` model you built for real, the way pre-training teams do at small scale. Prepare data and batches, check the initialisation, use AdamW with warmup, cosine decay and clipping, write a resumable loop with accumulation and mixed precision, evaluate with perplexity and bits per byte, compare the variants from the Transformer track under the same budget, fit a small scaling law, and diagnose failed runs. Every chart is a real CPU training run on this app's own lesson text, and the same code trains on your GPU with one command (`python -m tiny_tf.train`).
---

## S01 · Data: text → tokens → train/validation split → random-window batches
paper: Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2, byte-level BPE), 2019 | https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
code: tiny_tf.train.ByteTokenizer, tiny_tf.train.split, tiny_tf.train.get_batch
exercise: t28_data
viz: tdata
tier: code from memory

**Why it matters.** Most "my model doesn't train" problems are data problems: targets not shifted, the validation set
overlapping the training set, or batches that always come from the start of the file.

**Tokens.** We use **UTF-8 bytes** as tokens: vocabulary V = 256, lossless for any text, nothing to train or download.
GPT-2's byte-level BPE starts from exactly these 256 symbols and then merges frequent pairs (week 10 builds BPE). Bytes
make sequences about 4× longer than BPE tokens for English, which costs compute but keeps this track self-contained.

**Split before anything else.** Hold out a **contiguous** stretch (the last 10% here) as validation. A random split of
windows would put near-copies of training text into validation and make the validation loss look better than it is.

**Batches.** A language model is trained on next-token prediction, so a training example is a window of T+1 tokens:

```
x = data[i : i+T]          # inputs
y = data[i+1 : i+T+1]      # targets: the same window shifted left by one
```

With B random start positions per step, one batch gives B·T prediction problems (every position predicts its next
token at once, thanks to the causal mask). Sampling windows at random positions is the standard "infinite stream"
setup used for pre-training (nanoGPT works this way); epochs matter little when the corpus is much larger than the run.

**Sizes to state in an interview.** Tokens per step = B · T · accumulation steps. Here 16 × 64 = 1,024 tokens per step,
600 steps ≈ 0.6 M tokens, on a corpus of about 0.4 M training tokens.

**Train on your own text.** The same code runs on any UTF-8 file, on CPU, CUDA or Apple MPS:

```bash
python -m tiny_tf.train --data input.txt --steps 2000 --d 128 --layers 4 --heads 4 --seq 128
python -m tiny_tf.train --data input.txt --attention gqa --kv-heads 1      # any variant from the Transformer track
```

A classic small corpus is Tiny Shakespeare (about 1 MB, public domain) from Karpathy's char-rnn repository:
<https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt>. The command prints the
validation loss as it goes and a sample at the end, saves a checkpoint, and resumes from it if you run it again.

> **Interview angle.** "How do you build batches for LM pre-training?" Random windows of T+1 tokens, targets shifted
> by one, documents separated by an end-of-text token, validation held out by document or by a contiguous range.

## S02 · Initialisation and the three sanity checks
paper: Karpathy, "A Recipe for Training Neural Networks", 2019 | https://karpathy.github.io/2019/04/25/recipe/
code: tiny_tf.train.init_gpt2, tiny_tf.train.expected_init_loss, tiny_tf.train.grad_norms
exercise: t29_init
viz: tinit
tier: code from memory

**Check 1 — the loss at initialisation.** If the model outputs nearly uniform probabilities at the start, the
cross-entropy is −log(1/V) = **ln V** (5.55 for V = 256). That needs small logits: weights with a small standard deviation
(GPT-2 uses N(0, 0.02)). A much larger initial loss means the model starts out *confidently wrong*, and the first few
hundred steps are spent undoing the initialisation.

**GPT-2's residual scaling.** Each block adds two outputs (attention and MLP) into the residual stream, so after L
blocks the stream's variance grows like 2L × the variance of one write. GPT-2 scales the weights of the layers that
*write* into the residual stream (`wo`, the MLP's down projection) by **1/√(2L)**, which keeps activations at a similar
scale for any depth. In `init_gpt2` that is the `RESIDUAL_OUT` list.

**Check 2 — overfit one batch.** Train on one fixed batch. A correct model, loss and optimiser drive the loss
towards zero within a few hundred steps. If it can't, the bug is in the code (shift, mask, loss, optimiser), not in
the amount of data.

**Check 3 — gradients reach every parameter.** After one backward pass, every parameter should have a non-zero,
finite gradient. A parameter with `grad is None` is not connected to the loss (a common bug with weight tying or
modules created but never called).

The first chart trains the 2-layer model from three initialisations: GPT-2's, PyTorch's defaults
(Kaiming-uniform for every Linear, std ≈ 1/√(3·fan_in) ≈ 0.07 here; the tied head shares it with the embedding), and
std = 1 everywhere. Std = 1 starts at a loss of about 23 and is still behind after 300 steps. PyTorch's larger default
weights often learn *faster* than 0.02 in a model this shallow, which is a fair result and worth saying in an
interview: GPT-2's scheme is about **depth**. The second chart shows why, without any training: in a 32-layer model the
residual stream grows about 6× through the stack with std 0.02 and no scaling, and about 10× with PyTorch's defaults,
but stays flat with the 1/√(2L) residual scaling.

> **Interview angle.** "Your loss starts at 40. What's wrong?" Logits are too large at init: check the weight scale,
> the tied head (the embedding std is the head std), and that you're not applying softmax twice.

## S03 · AdamW, weight-decay groups, warmup + cosine and gradient clipping
paper: Loshchilov & Hutter, "Decoupled Weight Decay Regularization" (AdamW), ICLR 2019 | https://arxiv.org/abs/1711.05101
code: tiny_tf.train.param_groups, tiny_tf.train.lr_at, tiny_tf.train.Trainer.train_step
exercise: t30_optim
viz: tschedule
tier: code from memory

**AdamW.** Adam keeps per-parameter moving averages of the gradient m and its square v, and steps by
m̂ / (√v̂ + ε). With L2 regularisation added to the loss, the decay would also be divided by √v̂, so parameters with
large gradients would be decayed less. **AdamW decouples** it: θ ← θ − lr · (m̂ / (√v̂ + ε) + λθ). LLM recipes use
β₂ = 0.95 (instead of 0.999) so v adapts faster when gradients change scale, and λ ≈ 0.1.

**Which parameters to decay.** Decay the **matrices** (linear and embedding weights). Don't decay **vectors**: norm gains
and biases. Decaying a norm's gain pulls it towards zero, which fights the normalisation. `param_groups` splits by
`p.dim() >= 2` and counts tied weights once.

**Warmup, then cosine decay.**

```
lr(t) = max_lr · (t+1)/W                                       for t < W (linear warmup)
lr(t) = min_lr + ½(max_lr − min_lr)(1 + cos(π (t−W)/(S−W)))    for W ≤ t ≤ S
```

Early in training Adam's v estimates are poor and gradients are large; a full learning rate then can push the model
into a bad region it never recovers from. Warmup avoids that (Goyal et al. 2017 for large batches; standard for
transformers). Cosine decay to about max_lr/10 then anneals the noise at the end, which lowers the final loss
(Loshchilov & Hutter, SGDR, 2017). Some recent recipes use **warmup–stable–decay (WSD)** instead (MiniCPM, 2024): hold the peak, then decay
quickly in the last ~10%. It reaches a final loss comparable to cosine and lets you continue training from the stable
phase without restarting the schedule.

**Gradient clipping.** If the global gradient norm ‖g‖ exceeds c (usually 1.0), scale every gradient by c/‖g‖
(Pascanu et al. 2013). It turns rare huge updates, the usual start of a loss spike, into normal-sized ones.
Log ‖g‖ every step: it is the best early-warning signal you have.

The chart trains the same model for 2,400 steps (about 24 tokens per parameter, past the Chinchilla ratio) with: the
baseline recipe; a constant learning rate; the baseline without warmup; and the baseline without weight decay. Note
that the ranking depends on run length: in an earlier 600-step version of this experiment, the constant learning rate
was ahead, because a model that far from convergence gains more from a higher average learning rate than from
annealing. Schedules pay off at the end of a run, so compare them at the length you'll actually train for. S08 shows
what a learning rate that is far too high does.

> **Interview angle.** Be ready to write `lr_at` and a parameter-group split from memory, and to explain why
> β₂ = 0.95 and why norms aren't decayed.

## S04 · The training loop: accumulation, mixed precision, evaluation, checkpoint and exact resume
paper: Micikevicius et al., "Mixed Precision Training", ICLR 2018 | https://arxiv.org/abs/1710.03740
code: tiny_tf.train.TrainConfig, tiny_tf.train.Trainer.train_step, tiny_tf.train.Trainer.state_dict, tiny_tf.train.Trainer.load_state_dict
exercise: t31_trainer
viz: taccum
tier: code from memory

**The order of operations in one step.** Set the learning rate for this step → `zero_grad` → for each micro-batch:
forward, `loss / accum`, `backward` → clip → `optimizer.step()` → step += 1. Every line is a classic interview bug if
it's out of place: zero_grad inside the micro-batch loop throws gradients away; forgetting `/ accum` multiplies the
effective learning rate by accum; clipping after `step()` does nothing.

**Gradient accumulation.** Gradients add up across `backward()` calls, so k micro-batches of size b give the gradient
of one batch of size k·b (exactly, for a mean loss, if you divide each micro-batch loss by k). Use it when the batch you
want doesn't fit in memory. The chart shows 4 × 4 tracking 1 × 16 closely, while a plain batch of 4 is noisier.

**Mixed precision.** Run matmuls in **bf16** (same exponent range as fp32, so no loss scaling is needed, unlike fp16)
while the optimiser keeps fp32 master weights and states. `torch.autocast("cuda", dtype=torch.bfloat16)` around the
forward pass and loss is all it takes; `Trainer` turns it on automatically on GPUs that support it.

**Evaluation inside the loop.** Every N steps, compute the loss on a **fixed** set of validation windows under
`torch.no_grad()` and `model.eval()`, then switch back to `train()`. Fixed windows make evaluations comparable
across steps and runs.

**Checkpoint and exact resume.** Save the model **and** the optimiser state (Adam's m and v), the step counter (it sets
the learning rate), and the **random-number state** of the batch sampler. Restore all four and the resumed run is
bit-identical to one that never stopped; the exercise's test checks exactly that. Forgetting the optimiser state
causes a loss bump after every restart; forgetting the RNG state silently repeats data.

> **Interview angle.** "Write a training loop with gradient accumulation and clipping" is one of the most asked
> PyTorch prompts. Say what you checkpoint and why.

## S05 · Evaluating a language model: validation loss, perplexity, bits per byte, samples
paper: Gao et al., "The Pile: An 800GB Dataset of Diverse Text for Language Modeling" (bits per byte), 2020 | https://arxiv.org/abs/2101.00027
code: tiny_tf.train.Trainer.evaluate, tiny_tf.train.perplexity, tiny_tf.train.bits_per_byte
exercise: t32_eval
viz: teval
tier: explain and sketch

**Validation loss** is the average next-token cross-entropy in nats on held-out text. **Perplexity** = e^loss: the
model is as uncertain as a uniform choice among that many tokens (256 at initialisation here).

**Compare models with different tokenizers in bits per byte.** Loss per token depends on how much text a token
covers, so a model with a larger vocabulary has a higher loss per token but covers more text per token.
Bits per byte = loss / ln 2 / (bytes per token) is tokenizer-independent; The Pile reports BPB for this reason. With
byte tokens the two differ only by the ln 2 factor.

**Watch the gap.** Training and validation loss should fall together. When the training loss keeps falling and the
validation loss turns up, the model is memorising (the chart's tiny-data run trains on 20 k tokens for 1,000 steps).
Remedies, cheapest first: more data, fewer steps, weight decay or dropout, a smaller model.

**Read samples.** Generating a few lines every few hundred steps catches problems a single number hides: repetition,
garbage after a tokenizer change, or a model that only learned the most common word. The samples below come from the
baseline run.

> **Interview angle.** "Why can't you compare the perplexity of Llama and GPT-2 directly?" Different tokenizers;
> compare bits per byte on the same text, or compare on downstream tasks.

## S06 · Fair comparisons and evals: quality, recall, memory and latency for every variant
paper: Narang et al., "Do Transformer Modifications Transfer Across Implementations and Applications?", EMNLP 2021 | https://arxiv.org/abs/2102.11972
code: tiny_tf.train.next_token_accuracy, tiny_tf.train.copy_task, tiny_tf.train.copy_batch, tiny_tf.train.latency, tiny_tf.train.cache_bytes
exercise:
viz: tcompare
tier: explain and sketch

**Same budget, one change at a time.** To learn what an architectural change buys, hold everything else fixed:
data, tokens seen, steps, optimiser, schedule and seed, and change one `ModelConfig` field. Report parameters (and
*active* parameters for MoE), throughput and memory next to the loss, because a change that wins on loss but halves
throughput may lose at equal *time*.

**Every variant you built, one scoreboard.** All 12 are trained for 1,200 steps (about 1.2 M tokens) with
three seeds each, then evaluated the same way:

| Variant | What it is supposed to buy |
|---|---|
| 2017 block (post-norm, LayerNorm, GELU, learned positions) | the original recipe, as a baseline |
| 2026 block (pre-norm, RMSNorm, SwiGLU, RoPE) | the modern default; the reference row |
| + QK-norm | stability at high learning rates (S08) |
| GQA with 2 KV heads, MQA with 1 | a 2× and 4× smaller KV cache |
| MLA (latent 16 + RoPE key 8) | a compressed KV cache |
| Sliding window of 16 tokens | a cache capped at the window |
| MoE, 4 experts top-2, aux-loss and DeepSeek aux-free routing | more FFN capacity at the same active compute |
| Looped: 2 blocks run as 3 layers | more depth per parameter |
| Hybrid: one Mamba layer + one attention layer | half the layers keep a fixed-size state |
| No positional encoding | a control |

**What is measured, and why each number matters.**

* **Quality:** validation loss (mean and min–max over seeds) and next-byte top-1 accuracy on the same held-out windows.
* **In-context recall (associative recall):** a fresh copy of each variant is trained for 2,000 steps on a synthetic
  task: a random segment, a separator, then the same segment again. Predicting the second copy requires finding the
  matching token `L + 1` positions back and copying what followed it (an *induction head*, Olsson et al. 2022). It is
  scored at two distances, 9 and 41 tokens back; chance is 1/63. Learning this circuit is a sudden phase transition
  (Olsson et al. saw the same in larger models): a seed either solves it (accuracy near 1) or stays at chance, so the
  chart reports how many of the three seeds solved each distance rather than a misleading average. This is the test that exposes the trade-off a loss
  average hides: a 16-token window can reach 32 tokens through two layers at most, and attention needs position
  information to know *which* token came next. Synthetic recall tasks like this (Arora et al.'s Zoology, 2023) are
  how papers compare attention with SSMs and other efficient layers; needle-in-a-haystack and RULER are the
  long-context, natural-text versions.
* **Memory:** the decode cache actually held after 224 tokens (K/V, latents or recurrent state), its ratio to the
  reference, and how it grows with context (linear, capped, or half linear for the hybrid).
* **Latency:** prefill time for 192 tokens and decode time per token with the cache, batch 1, one CPU thread.
  At 100 k parameters these times are dominated by Python and kernel overhead, so read them for the method, not the
  ranking; on a GPU at 7 B scale decode is memory-bandwidth-bound and the cache column becomes the speed column.

**How to read small-scale results.** In this setup three seeds of the *same* model differ by about 0.1 nats after 600
steps, which can be larger than the gap between two attention variants. A difference counts only when the seed
ranges don't overlap. Narang et al. re-implemented dozens of published transformer modifications in one codebase and
found that most did **not** improve performance, and that the ones that did were mostly small changes; it is the
reference for why one-change, same-budget ablations with several seeds matter.

> **Interview angle.** "GQA made your validation loss slightly worse. Do you ship it?" Yes if the KV-memory saving
> buys a larger batch or longer context at serving time; give the numbers (S07 of the Transformer track).

## S07 · A small scaling law, and compute-optimal training
paper: Hoffmann et al., "Training Compute-Optimal Large Language Models" (Chinchilla), NeurIPS 2022 | https://arxiv.org/abs/2203.15556
code: tiny_tf.train.count_params, tiny_tf.train.train_flops, tiny_tf.train.chinchilla_optimal, tiny_tf.train.fit_power_law
exercise: t33_scaling
viz: tscaling
tier: explain and sketch

**Compute.** Training costs about **C ≈ 6·N·D** FLOPs for N parameters and D tokens: 2N per token forward
(one multiply-add per weight) and twice that backward.

**Power laws.** Kaplan et al. (2020) found that loss falls as a power law in parameters, data and compute over many
orders of magnitude, when the other two don't bottleneck: L(N) ≈ (N_c / N)^α. On log–log axes that is a straight line.
The chart trains six widths (7 k to 220 k non-embedding parameters) for the same 1,200 steps and fits the line.
The fitted exponent comes out near 0.08, close to Kaplan et al.'s α_N ≈ 0.076, but at this scale, with one seed
and a fixed token budget, treat that as a coincidence; the point is the method large labs extrapolate with.

**Compute-optimal size.** Hoffmann et al. (Chinchilla) re-ran the analysis with learning-rate schedules matched to each
run length and found that for a fixed compute budget, N and D should grow **equally**, at about **20 tokens per
parameter**; earlier models such as GPT-3 were under-trained. With C = 6ND and D = 20N: N = √(C/120), D = 20N.

**Why modern models break the rule on purpose.** Chinchilla minimises *training* compute. A model that will serve
billions of requests is cheaper overall if it's smaller and trained far longer (Llama 3 8B saw about 15 T tokens,
≈ 1,900 tokens per parameter). Say both in an interview: compute-optimal for training, over-trained for inference.

> **Interview angle.** "You have 10²² FLOPs. How big a model and how many tokens?" N = √(10²²/120) ≈ 9 B parameters,
> D ≈ 180 B tokens, then adjust for inference cost.

## S08 · Debugging failed runs: spikes, divergence and plateaus
paper: Wortsman et al., "Small-scale proxies for large-scale Transformer training instabilities", ICLR 2024 | https://arxiv.org/abs/2309.14322
code: tiny_tf.train.Trainer.train_step, tiny_tf.train.grad_norms
exercise:
viz: tdebug
tier: explain and sketch

**Read three curves together:** training loss, gradient norm and learning rate. Most failures have a signature:

| Symptom | Likely cause | First fixes |
|---|---|---|
| Loss never moves from ln V | no gradient reaching the weights, LR 0, wrong targets | overfit-one-batch test, check `grad` of every parameter |
| Loss falls, then explodes to NaN | learning rate too high, no warmup, fp16 overflow | warmup, lower LR, clipping, bf16 |
| Sudden spikes that recover | rare huge gradients, attention logits growing | clipping, lower LR, QK-norm |
| Plateau at a high loss | LR too low, too much weight decay, model too small | LR sweep, check the schedule |
| Val loss rises while train falls | overfitting | more data, fewer steps, regularisation |
| Loss bump after a restart | optimiser state or step counter not restored | checkpoint all of it (S04) |

**Instabilities can be studied small.** Wortsman et al. reproduced two large-model failure modes in small models by
raising the learning rate: **attention-logit growth** (fixed by **QK-norm**, `qk_norm=True` in `ModelConfig`) and
**output-logit divergence** (fixed by the **z-loss**, which penalises log² of the softmax normaliser, as in PaLM).
They also showed that warmup, decoupled weight decay and μParam make the final loss less sensitive to the learning
rate. The chart is a small version of the same experiment: the base model at a learning rate of 0.1 (33× the
baseline's 3e-3) for 600 steps, compared with the normal-rate run. What these runs show:

* With no warmup and no clipping, gradient norms reach about 26 (the normal run never exceeds 2) and the
  validation loss ends at 2.82 against 2.32 at the normal rate.
* Warmup plus clipping alone keeps gradient norms under 5 but does **not** fix the loss here (2.88): the problem is
  not single huge steps but attention logits that grow too large.
* QK-norm alone brings it to 2.35, and QK-norm with warmup and clipping to **2.19, better than the normal-rate
  baseline**: once the attention logits are kept in range, the higher learning rate is usable.

That is the pattern Wortsman et al. report at larger scale, reproduced on a laptop CPU.

**Learning-rate sweep first.** Before anything else, train for a few hundred steps at 3–5 learning rates spaced 3×
apart and pick the best: the learning rate is the hyperparameter that matters most, and its optimum shifts with
width (which μP is designed to fix).

> **Interview angle.** "Your run spiked at step 20k and never recovered. What do you do?" Roll back to the last good
> checkpoint, look at the gradient norm and per-layer statistics just before the spike, skip or inspect the batch,
> lower the LR or add QK-norm/z-loss, and resume. Many large runs restart from a checkpoint a few hundred steps before
> a spike with the offending batches skipped.
