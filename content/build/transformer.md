---
title: Build an LLM — a transformer from scratch, one increment at a time
goal: Write a small decoder-only transformer yourself, then grow it into the architectures shipping in 2026, reusing code through inheritance and composition. Each step adds one idea from one paper, proves it with a test that reduces to the previous step, and shows with a chart what it improves and what it costs. By the end you can code every core piece from memory in an interview and explain the rest.
---

## S01 · Scaled dot-product attention and the causal mask
paper: Vaswani et al., "Attention Is All You Need", NeurIPS 2017 | https://arxiv.org/abs/1706.03762
code: tiny_tf.attention.sdpa, tiny_tf.attention.attention_mask
exercise: t01_attention
viz: attention
tier: code from memory

**Why.** A language model must decide, for every position, which earlier tokens matter. Recurrent networks squeeze
the whole past into one state vector, processed one step at a time. Attention lets every position look **directly**
at every earlier position, in parallel, with weights learned from content.

**The idea in plain words.** Each token produces three vectors: a **query** ("what am I looking for?"), a **key**
("what do I contain?") and a **value** ("what do I pass on if chosen?"). A token's output is a weighted average of all
values, where the weights come from how well its query matches each key. The weights are a softmax of the dot
products, so they are positive and sum to 1.

```math
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V,\qquad M_{ij}=\begin{cases}0 & j\le i\\-\infty & j>i\end{cases}
```

**Why divide by √d_k?** If the entries of q and k are independent with variance 1, their dot product over d_k
dimensions has variance d_k. Large scores push the softmax into saturation, where it is nearly one-hot and its gradient
is nearly zero. Dividing by √d_k keeps the variance at 1. **Why the mask M?** In a language model, position i must not
see tokens after it (that would be cheating at training time). Setting those scores to −∞ makes their softmax weight
exactly 0.

**From paper to code.**

| Paper | `tiny_tf` |
|---|---|
| QKᵀ | `q @ k.transpose(-2, -1)` with q (B, H, T, D) and k (B, H, T, D) → scores (B, H, T, T) |
| ÷ √d_k | `* scale`, with `scale = 1 / math.sqrt(q.shape[-1])` |
| + M (causal) | `scores.masked_fill(~allowed, -inf)`, where `allowed = k_pos <= q_pos` |
| softmax | `torch.softmax(scores.float(), dim=-1)`, computed in fp32 for stability |
| · V | `weights @ v` |

**What the paper leaves out.** The paper describes the computation, not the engineering. Real implementations:
compute the softmax in fp32 even in bf16 models; build the mask from **positions** rather than indices, so it stays
correct when the key/value cache holds earlier tokens (S06); and never materialise the T×T matrix at long context
(FlashAttention does it in tiles; see the inference track).

**Check yourself.** Change the last token's key and value: outputs for all earlier positions must not change. That
is the causal property, and it's the first test of the exercise.

## S02 · Multi-head attention
paper: Vaswani et al., "Attention Is All You Need", §3.2.2 | https://arxiv.org/abs/1706.03762
code: tiny_tf.attention.Attention, tiny_tf.attention.MultiHeadAttention
exercise: t02_mha
viz: heads
tier: code from memory

**Why.** One attention pattern per layer is limiting: a token may need to look at its subject, its previous word and
a matching bracket at the same time. **Multiple heads** run several attentions in parallel on smaller projections and
concatenate the results.

```math
\mathrm{MHA}(X)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W^O,\qquad \mathrm{head}_i=\mathrm{Attention}(XW_i^Q,\,XW_i^K,\,XW_i^V)
```

With d_model = h · d_head, the cost equals one big attention; each head just works in its own d_head-dimensional
subspace.

**From paper to code.** The h separate W_i^Q matrices are stored as **one** `nn.Linear(d, h·d_head)`. Its output is
reshaped to (B, T, h, d_head) and transposed to (B, h, T, d_head), so a single batched `sdpa` call runs all heads.

| Paper | `tiny_tf.MultiHeadAttention` |
|---|---|
| W_i^Q for i = 1…h | `self.wq = nn.Linear(d, h*dh)`; `split()` reshapes into heads |
| head_i | one slice of the (B, h, T, dh) tensor in `sdpa(q, k, v, mask)` |
| Concat · W^O | `out.transpose(1, 2).reshape(B, T, h*dh)` then `self.wo` |

**The class design (this is where OOP pays off).** `Attention` is the base class: it holds the config and the
positional encoding, and defines the call signature `forward(x, positions, cache)` plus `new_cache()`.
`MultiHeadAttention` implements it, with one deliberately small hook, `kv_heads()`, that later subclasses
override. Every attention variant in this track plugs into the same `Block` without the block changing.

**Interview angle.** Be ready to write `split` and the merge from memory, and to state the shapes after every line.
Shape bugs are the most common failure in live coding.

## S03 · Positional information: sinusoidal, learned and RoPE
paper: Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", 2021 | https://arxiv.org/abs/2104.09864
code: tiny_tf.pos.Sinusoidal, tiny_tf.pos.Learned, tiny_tf.pos.RoPE, tiny_tf.pos.apply_rope, tiny_tf.pos.rotate_half
exercise: t03_rope
viz: rope
tier: code from memory

**Why.** Attention is **permutation-invariant**: shuffle the tokens and each output just moves with its token. Word
order has to be injected.

**Absolute encodings (2017–2020).** Add a position vector to each token embedding: fixed sinusoids at geometrically
spaced frequencies (the original paper) or a learned table (GPT-2). Simple, but positions beyond the training length
are unseen, and attention scores depend on absolute rather than relative position.

**RoPE (used by almost every 2023–26 LLM).** Instead of adding, **rotate**. Split q and k into 2-D pairs and rotate
pair i at position m by the angle m·θ_i, with θ_i = 10000^(−2i/d). Because rotations compose, the dot product between a
query at position m and a key at position n depends only on **m − n**:

```math
\langle R_{m}q,\;R_{n}k\rangle=\langle q,\;R_{n-m}k\rangle,\qquad \theta_i=\mathrm{base}^{-2i/d}
```

Low-index pairs rotate fast (they encode fine, local position); high-index pairs rotate slowly (coarse, long-range
position).

**From paper to code.** Instead of building rotation matrices, use the identity R·x = x·cos + rotate_half(x)·sin:

| Paper | `tiny_tf.pos` |
|---|---|
| θ_i = base^(−2i/d) | `inv_freq = theta ** (-arange(0, dim, 2) / dim)` |
| angle m·θ_i | `positions[:, None] * inv_freq[None, :]`, duplicated to match the layout |
| R_m x | `x * cos + rotate_half(x) * sin` |

**The layout trap.** The paper pairs **adjacent** dimensions (2i, 2i+1). Llama-style code (GPT-NeoX layout) pairs
dimension i with i + d/2, which is what `rotate_half` does. Both are valid rotations, but weights trained with one
layout produce garbage with the other: a classic bug when porting checkpoints.

**Beyond the training length.** Position interpolation, NTK-aware scaling and YaRN rescale the frequencies to extend
context (week 10 D5). In 2025–26 some hybrids even drop positional encoding in their global layers ("NoPE") and rely
on the local layers for order.

## S04 · Norms, residuals and the feed-forward network: from the 2017 block to the 2026 block
paper: Xiong et al., "On Layer Normalization in the Transformer Architecture", ICML 2020 | https://arxiv.org/abs/2002.04745
code: tiny_tf.norm.LayerNorm, tiny_tf.norm.RMSNorm, tiny_tf.ffn.GELUMLP, tiny_tf.ffn.SwiGLU, tiny_tf.block.Block
exercise: t04_block
viz: prenorm
tier: code from memory

**The block.** Each layer is attention (mixing information **across** positions) followed by a feed-forward network
(processing each position **independently**), each wrapped in a residual connection and a normalisation layer.

**Post-norm vs pre-norm.** The 2017 block normalises *after* adding the residual: x = N(x + F(x)). Deep post-norm
stacks are hard to train without learning-rate warm-up, because gradients near the output are large. **Pre-norm**
normalises the input of each sublayer and leaves the residual path untouched: x = x + F(N(x)). Now there's a clean
identity path from output to input, so gradients flow through any depth. Almost every modern LLM is pre-norm (some add
an extra norm after the sublayer as well).

**LayerNorm → RMSNorm.** LayerNorm subtracts the mean and divides by the standard deviation (Ba et al. 2016).
RMSNorm (Zhang & Sennrich 2019) drops the mean subtraction and the bias: x / √(mean(x²) + ε) · γ. It's cheaper and
works as well, and it's the 2026 default.

**GELU MLP → SwiGLU.** The original FFN is W₂·act(W₁x) with a 4× wider hidden layer. **SwiGLU** (Shazeer 2020)
multiplies two projections, one through SiLU acting as a learned gate: W₂·(SiLU(W₁x) ⊙ W₃x). To keep the parameter
count of a 4·d MLP with three matrices, the hidden size becomes about 8/3·d.

```math
\mathrm{RMSNorm}(x)=\frac{x}{\sqrt{\tfrac1d\sum_i x_i^2+\epsilon}}\odot\gamma,\qquad \mathrm{SwiGLU}(x)=W_2\big(\mathrm{SiLU}(W_1x)\odot W_3x\big)
```

**From paper to code.** `Block` is pure **composition**: it receives any attention, any FFN and any two norms, plus a
`prenorm` flag, and its `forward` is four lines. `Block.from_config` asks the registries for the classes named in the
`ModelConfig`, the Factory pattern from P3/E2. Changing `ModelConfig(norm="layernorm", ffn="gelu", prenorm=False)` to
the defaults turns GPT-1 into a Llama-style block, with no other code changes.

**What the chart shows.** Gradient norms per layer at initialisation, for a 24-layer post-norm vs pre-norm stack:
post-norm gradients vary by orders of magnitude across depth; pre-norm keeps them flat.

## S05 · The full language model: embeddings, the LM head, training and sampling
paper: Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2), 2019 | https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
code: tiny_tf.model.DecoderLM, tiny_tf.model.sample
exercise: t05_lm
viz: training
tier: code from memory

**The model.** Token ids → embedding table (V × d) → (optional absolute positions) → N blocks → final norm → a
linear **LM head** to V logits. The head usually shares its weights with the embedding table (**weight tying**, Press
& Wolf 2017), which saves V·d parameters and helps small models.

**The objective.** Predict the next token: the loss is the cross-entropy between the logits at position t and the
true token at t+1, averaged over positions. With a vocabulary of V and random weights, the model is uniform at start,
so the initial loss is about **ln V** (5.55 for 256 byte tokens). If yours starts far above that, the initialisation
is off. **Perplexity** = exp(loss).

**Sanity test: overfit one batch.** A correct model and training loop drive the loss on a single repeated batch
towards 0 within a few hundred steps. It is the cheapest end-to-end test there is, and the first thing to try when
training "doesn't work".

**Sampling.** Greedy decoding takes the argmax; **temperature** T divides the logits (T < 1 sharper, T > 1 flatter);
**top-k** keeps the k most likely tokens; **top-p (nucleus)** keeps the smallest set whose probability reaches p
(Holtzman et al. 2019). `sample()` applies them in that order. A useful check: top-k = 1 must equal greedy.

**Train it properly.** This step trains for a few seconds to show the loss falling. The **Train a small LLM**
track does it the way pre-training teams do at small scale: data and batches, initialisation checks, AdamW with warmup
and cosine, a resumable loop, evaluation, fair comparisons of the variants you build below, scaling and debugging.

**Interview angle.** "Write a GPT forward pass and a generate loop" is one of the most reported ML coding
questions. Know the shapes: idx (B, T) → embeddings (B, T, d) → logits (B, T, V), and the loss uses logits[:, :-1]
against idx[:, 1:].

## S06 · The KV cache: turning O(T²) decoding into O(T)
paper: Pope et al., "Efficiently Scaling Transformer Inference", MLSys 2023 | https://arxiv.org/abs/2211.05102
code: tiny_tf.cache.KVCache, tiny_tf.model.DecoderLM.generate
exercise: t06_kv_cache
viz: kvcache
tier: code from memory

**Why.** Generating token t+1 needs attention over all previous tokens. Recomputing every key and value from scratch
at each step costs O(T) work per layer per token, so O(T²) for the whole generation. But keys and values of past
tokens **never change** in a causal model. Cache them: each new token computes only its own q, k and v, appends k
and v to the cache, and attends over the whole cache.

**Two phases.** **Prefill** processes the whole prompt at once (big matrix multiplies, compute-bound). **Decode**
produces one token per step (small multiplies that read the entire cache and all weights, memory-bandwidth-bound). This
split drives the whole inference-engineering track.

**From paper to code.**

* `KVCache.update(k, v, positions)` concatenates the new keys and values along the time dimension and stores their
  **absolute positions**.
* Keys are cached *after* RoPE, so they never need rotating again.
* The mask is built from `q_pos` and `k_pos`, so a single query at position 57 correctly sees cached keys 0…57.

**Cost.** Cache size = 2 (K and V) × layers × kv_heads × head_dim × bytes per value, **per token**. For a 32-layer
model with 32 heads of 128 dimensions in bf16, that's 512 KiB per token, or 64 GiB at 128K context: more than the
weights. Every later attention increment (GQA, MLA, sliding windows, linear and sparse attention) is largely about
shrinking this number.

**The test that proves it.** Decoding token by token with the cache must give the same logits as one full forward
pass over the whole sequence (to within float error). The exercise checks prefill + decode against full forward for
every variant.

## S07 · Grouped-query and multi-query attention
paper: Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", EMNLP 2023 | https://arxiv.org/abs/2305.13245
code: tiny_tf.attention.GroupedQueryAttention
exercise: t07_gqa
viz: kvladder
tier: code from memory

**Why.** Decode speed is limited by reading the KV cache from memory. **Multi-query attention** (Shazeer 2019) keeps
many query heads but only **one** key/value head shared by all of them, which shrinks the cache by a factor of h but
costs some quality. **Grouped-query attention** sits in between: n_kv groups, each shared by h/n_kv query heads. Llama
3, Qwen 2/3, Mistral and Gemma all use it.

**From paper to code: one overridden method.** This is the clearest example of reuse by inheritance in the track.

```python
class GroupedQueryAttention(MultiHeadAttention):
    def kv_heads(self) -> int:
        return self.cfg.kv_heads
```

Everything else is inherited. `MultiHeadAttention.__init__` already sizes `wk` and `wv` by `kv_heads()`, and
`expand_kv` already repeats each K/V head `n_heads // n_kv` times before `sdpa`. With n_kv = n_heads it *is* MHA, with
the same parameter names, so an MHA checkpoint loads into it unchanged (the test does exactly that). With n_kv = 1 it is
MQA.

**Converting a trained MHA model** to GQA: mean-pool the K and V projection heads within each group, then
"uptrain" briefly (about 5% of the original compute, per the paper).

**The KV ladder** (reference model: d = 4096, 32 layers, 32 heads of 128, bf16):

| Attention | KV per token | At 128K context |
|---|---|---|
| MHA | 512 KiB | 64 GiB |
| GQA, 8 KV heads | 128 KiB | 16 GiB |
| MQA | 16 KiB | 2 GiB |
| MLA (d_c = 512, d_R = 64), S10 | 36 KiB | 4.5 GiB |

These numbers are computed by `tiny_tf.analysis.kv_bytes_per_token`, and the test pins them.

## S08 · Sliding-window attention and the rolling cache
paper: Jiang et al., "Mistral 7B", 2023 | https://arxiv.org/abs/2310.06825
code: tiny_tf.attention.SlidingWindowAttention, tiny_tf.cache.RollingKVCache
exercise: t08_swa
viz: window
tier: should code

**Why.** Most of what a token needs is nearby. Restricting each layer to the last W tokens makes attention cost O(T·W)
instead of O(T²), and the cache never needs more than W entries. Information still travels further than W: through L
stacked layers, the receptive field grows to about L·W.

**How it is used in 2025–26.** Pure sliding windows lose long-range recall, so models **interleave** local and global
layers: Gemma 3 uses 5 local (1,024-token window) for every global layer, and gpt-oss alternates banded and full
layers. The global layers hold the long-range information; the local layers are cheap.

**From paper to code.** Another small subclass, this time of GQA:

* a `window` attribute that `attention_mask` turns into the band condition `q_pos − k_pos < W`;
* `new_cache()` returns a `RollingKVCache`, which drops entries older than the window needs.

With W ≥ sequence length, the band includes everything, so it equals full causal attention. The test loads the same
weights into both and compares.

**What the chart shows.** The two masks side by side, and cache memory against context: full attention grows linearly,
sliding-window stays flat at W.

## S09 · Mixture-of-Experts: more parameters, the same compute per token
paper: Fedus, Zoph & Shazeer, "Switch Transformers", JMLR 2022 | https://arxiv.org/abs/2101.03961
code: tiny_tf.ffn.TopKMoE
exercise: t09_moe
viz: moe
tier: should code

**Why.** Quality grows with parameters, but compute per token grows with *active* parameters. A
**Mixture-of-Experts** layer replaces the single FFN with E expert FFNs and a **router** that sends each token to only
its top-k experts. Total parameters grow by E×; compute per token grows only by k×. Since 2024 almost every frontier
open model has been an MoE: DeepSeek-V3/V4, Qwen3/3.5, Kimi K2/K3, GLM-4.5/5, MiniMax M2.

```math
y=\sum_{i\in\mathrm{TopK}(p(x))}\frac{p_i(x)}{\sum_{j\in\mathrm{TopK}}p_j(x)}\,E_i(x),\qquad p(x)=\mathrm{softmax}(W_r x)
```

**The catch: load balance.** Left alone, the router collapses onto a few experts: they get better, so they get
chosen more, and so on. The classic fix is an **auxiliary loss**, Switch's E·Σ f_i·P_i, where f_i is the fraction of
tokens sent to expert i and P_i its mean router probability. It is minimised (= 1) by a uniform router.

**2024–26 refinements, all in `TopKMoE`:**

* **Fine-grained experts plus shared experts** (DeepSeekMoE, arXiv 2401.06066): many small experts give more
  combinations, and one or two always-on shared experts hold common knowledge. Set `n_shared_experts`.
* **Auxiliary-loss-free balancing** (DeepSeek-V3, arXiv 2412.19437): instead of a loss that fights the language-model
  objective, add a per-expert **bias** to the router scores used *only for selection*, and after each step nudge it:
  b_i += γ·sign(mean load − load_i). Set `router="aux_free"` and call `update_bias()`.

**From paper to code.** `route()` returns the gate weights and expert indices; `forward` loops over experts, gathers
their tokens with `nonzero`, runs the expert on just those tokens, and `index_add_`s the weighted results back. That
gather/scatter is exactly what expert-parallel systems distribute across GPUs with all-to-all communication
(week 12 D4).

**Tests and chart.** With one expert and k = 1 the layer equals a dense SwiGLU. Identical experts equal a single
expert. A uniform router gives an aux loss of exactly 1. The chart runs the aux-free bias update live and shows the
expert-load histogram flattening over steps, alongside total vs active parameters.

## S10 · Multi-head latent attention (DeepSeek, GLM-5, Kimi)
paper: DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", 2024 | https://arxiv.org/abs/2405.04434
code: tiny_tf.attention.MultiHeadLatentAttention, tiny_tf.cache.LatentCache
exercise: t10_mla
viz: mla
tier: explain and sketch (strong candidates code it)

**Why.** GQA shrinks the cache by sharing K/V heads, which loses some expressiveness. **MLA** instead compresses the
keys and values of *all* heads into one small **latent vector** c_KV per token and caches only that: d_c numbers
instead of 2·h·d_head. Each head reconstructs its own K and V with up-projections.

```math
c^{KV}_t=W^{DKV}x_t,\quad k^C_t=W^{UK}c^{KV}_t,\quad v_t=W^{UV}c^{KV}_t,\quad k^R_t=\mathrm{RoPE}(W^{KR}x_t),\quad k_t=[k^C_t;\,k^R_t]
```

**The absorption trick and why RoPE breaks it.** The score q·k^C = q·(W^{UK}c) = (W^{UK}ᵀq)·c, so at inference you can
fold W^{UK} into the query side and attend **directly over the cached latents**, never materialising K. RoPE inserts a
position-dependent rotation between q and W^{UK}, which would break the folding. So DeepSeek adds a small
**decoupled** RoPE key k^R (d_R dims, shared by all heads) that carries position, while the latent part stays
position-free.

**From paper to code.**

* `compress()` produces c_KV (normalised) and the rotated k_R, which are the only things in `LatentCache`.
* `forward(..., absorbed=True)` uses the folded path `einsum("bhtd,hdc->bhtc", q, W_UK)` and then scores against c_KV.
* The test checks that the absorbed path equals the naive path and that the cache holds d_c + d_R numbers per token.

**Where it went next.** DeepSeek-V3 kept MLA; V3.2 added a learned sparse selection on top (DSA); V4 compresses
further (CSA/HCA, week 13). GLM-5 and Kimi K2 adopted MLA too. In the KV ladder, MLA at d_c = 512 sits between GQA-8 and
MQA in memory while keeping per-head keys and values.

## S11 · Looped (recurrent-depth) transformers
paper: Zhu et al., "Scaling Latent Reasoning via Looped Language Models" (Ouro), 2025 | https://arxiv.org/abs/2510.25741
code: tiny_tf.model.LoopedLM, tiny_tf.model.exit_distribution
exercise: t11_looped
viz: looped
tier: explain and sketch

**Why.** A standard model spends the same compute on every token: one pass through N layers. A **looped**
transformer reuses a block of layers several times, so it can "think longer" without more parameters, and it can
choose how many loops to spend. The idea goes back to the **Universal Transformer** (Dehghani et al. 2018,
arXiv 1807.03819). It became practical in 2025 and shipped in 2026:

* **Huginn** (Geiping et al., Feb 2025, arXiv 2502.05171): a *prelude* encodes, a *recurrent core* runs a random number
  of times during training with the prelude output **re-injected** each loop, and a *coda* decodes.
* **Ouro** (ByteDance, Oct 2025): LoopLMs at 1.4B and 2.6B trained on 7.7T tokens, with a learned **exit gate** and
  an entropy-regularised exit distribution.
* **NVIDIA Dory1.0-4B** (Oct 2026, model card): 8 prelude, 20 core and 8 coda layers, run with 1–4 loops at inference.
  SWE-bench Verified rises 50.3 → 59.5 → 61.8 at 1, 2 and 4 loops, while a knowledge benchmark (AA-Omniscience) stays
  flat (10.03 / 10.08 / 10.03): **loops add reasoning, not knowledge**.
* **Thinking Machines Inkling 2 Mini** (Nov 2026): loops only the middle layers (7–18) three times through a gate
  initialised closed. Middle looping beat final-layer looping on 27 of 28 evaluations, and five passes cut
  chain-of-thought length from 3,703 to 1,661 tokens.

**The exit distribution (Ouro).** After loop i a gate gives λ_i = σ(w·h_i), the probability of stopping there given
you reached it. The probability of exiting exactly at loop i is

```math
p_i=\lambda_i\prod_{j<i}(1-\lambda_j),\qquad p_n=\prod_{j<n}(1-\lambda_j)\ \ (\text{the last loop takes the rest}),\qquad \sum_i p_i=1
```

Training uses the p-weighted mixture of the per-loop predictions; at inference you can stop when the cumulative exit
probability passes a threshold.

**From paper to code.** `LoopedLM` *inherits* from `DecoderLM` (same embeddings, head, `loss`, `generate`) and
overrides `make_blocks` and `forward`: prelude, then `n_loops` passes through the weight-tied `core` (re-injecting the
prelude output with a linear `inject` over [h; e]), the coda after every loop, and the gate. Each loop gets its own KV
cache slots, which is why looping multiplies KV memory unless the cache is shared across loops (Dory offers a
last-loop-only option).

**Tests.** With one loop and no injection the model equals a plain 3-layer `DecoderLM` with the same weights. The
parameter count is independent of `n_loops`. The exit probabilities sum to 1. Cached decoding equals the full forward.

## S12 · What comes next in the build
paper: Yang et al., "Gated Delta Networks: Improving Mamba2 with Delta Rule", ICLR 2025 | https://arxiv.org/abs/2412.06464
code: tiny_tf.attention.MultiHeadAttention
exercise:
viz: scoreboard
tier: roadmap

The next increments use the same base classes and the same reduction-test method. They are being added to this track
together with the **State Space Models → Mamba** and **inference engine** tracks:

* **Linear attention → DeltaNet → Gated DeltaNet → Kimi Delta Attention**: a fixed-size state updated per token,
  with recurrent and parallel forms that must agree (MiniMax-01 lightning attention; Qwen3-Next/3.5 hybrids at
  3 linear : 1 full layers; Kimi Linear and K3).
* **Learned sparse attention**: DeepSeek Sparse Attention's lightning indexer + top-k (V3.2), V4's compressed sparse and
  heavily compressed attention, GLM-5.2's IndexShare.
* **Multi-token prediction heads** (DeepSeek-V3, GLM-5), which double as speculative-decoding drafters.
* **QK-norm, attention sinks and output gates** (Qwen3, gpt-oss, Qwen3-Next): already available as flags or tiny
  subclasses.
* **Hyper-connections and mHC** (DeepSeek, arXiv 2512.24880): several residual streams with doubly-stochastic mixing.

The **scoreboard** below compares every configuration built so far: total and active parameters, KV-cache bytes per
token, and cache size at 32K context.
