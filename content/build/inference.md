---
title: Inference engineering — from a generate loop to a serving engine
goal: Understand why LLM inference is a memory-bandwidth problem and build, on top of your `tiny_tf` model, the pieces a modern engine (vLLM, SGLang, TensorRT-LLM, llama.cpp) is made of — roofline reasoning, paged KV memory with prefix sharing, continuous batching, KV quantisation, speculative decoding and tiled attention — each with a test and a chart of what it improves, current to December 2026.
---

## S01 · Prefill vs decode on the roofline
paper: Williams, Waterman & Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", CACM 2009 | https://doi.org/10.1145/1498765.1498785
code: tiny_tf.inference.matmul_intensity, tiny_tf.inference.attainable, tiny_tf.inference.Hardware
exercise:
viz: roofline
tier: explain and sketch (every inference interview)

**The roofline in one sentence.** A kernel's speed is capped either by compute (peak FLOP/s) or by memory (bandwidth ×
FLOPs per byte moved), whichever is lower. The **arithmetic intensity** I = FLOPs / bytes decides which. The **ridge
point** peak/bandwidth is where they meet: for an H100 SXM in dense bf16, about 989 TFLOP/s ÷ 3.35 TB/s ≈ 295 FLOP
per byte.

**Why decode is slow.** Multiplying a batch of n token vectors by a d × d weight costs 2·n·d² FLOPs and must read the
d² weights (2 bytes each in bf16) once, so I ≈ n FLOP/byte. In **prefill** n is the prompt length (thousands), well
above the ridge, so it is **compute-bound**. In **decode** n is the batch of sequences generating one token each, often
1–64, far below the ridge, so it is **bandwidth-bound**: the GPU spends most of its time streaming weights and KV
cache from memory, not computing. Single-stream decode speed ≈ bandwidth ÷ bytes read per token.

**What follows.** Almost every inference optimisation does one of three things:

* **raise n** by batching more sequences (continuous batching, S03);
* **read fewer bytes** per token: quantised weights and KV cache (S04), GQA/MLA/sparse attention (Build an LLM),
  paged memory to fit more sequences (S02);
* **produce more tokens per read**: speculative decoding and multi-token prediction (S05).

**The chart** puts prefill and decode as points on the H100 roofline, with a slider for the batch size.

## S02 · Paged KV cache and prefix sharing
paper: Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (vLLM), SOSP 2023 | https://arxiv.org/abs/2309.06180
code: tiny_tf.inference.BlockAllocator, tiny_tf.inference.PagedKVCache
exercise: t17_paged_kv
viz: paged
tier: should code (a block allocator is a common systems question)

**The problem.** A naive server reserves a contiguous KV buffer of the *maximum* length for every request. Most
requests end far earlier, so 60–80% of KV memory was wasted to fragmentation and over-reservation in the systems the
vLLM paper measured. Less free memory means smaller batches, which means slower decode (S01).

**The fix, borrowed from operating systems.** Split the KV cache into fixed-size **blocks** (say 16 tokens) from a
shared pool. Each sequence keeps a **block table** mapping its logical blocks to physical blocks, exactly like virtual
memory pages. Memory is allocated one block at a time as the sequence grows and returned when it finishes; waste is at
most one partly filled block per sequence.

**Prefix sharing for free.** Two requests with the same system prompt can point their block tables at the **same**
physical blocks, with a reference count per block. When one of them writes into a shared, partly filled block, it first
copies it (**copy-on-write**). vLLM's automatic prefix caching and SGLang's RadixAttention (arXiv 2312.07104) turn this
into a cache of prompt prefixes across requests, which matters a lot for agents and chat, where every call repeats a
long system prompt.

**From paper to code.** `PagedKVCache` has the same `update(k, v, positions)` interface as `KVCache`, so the `tiny_tf`
model runs on it unchanged. That is the payoff of designing caches as objects with one interface. `fork()` shares the
blocks; `_writable_last_block()` implements copy-on-write; `free()` releases them. Tests: identical logits to the
contiguous cache; forking allocates nothing; the first write after a fork copies exactly one block per layer; freeing
everything returns the pool to empty.

## S03 · Continuous batching
paper: Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models", OSDI 2022 | https://www.usenix.org/conference/osdi22/presentation/yu
code: tiny_tf.inference.simulate_batching, tiny_tf.inference.Request
exercise:
viz: batching
tier: explain and sketch

**Static batching** groups requests and runs the batch until **every** one has finished. Short answers sit idle while
the longest finishes, and new requests wait for the whole batch. **Continuous (iteration-level) batching** schedules at
every decoding step: finished sequences leave immediately and waiting ones join in their place. Because decode is
bandwidth-bound (S01), adding sequences to a step is nearly free until compute becomes the limit.

**Prefill interferes with decode.** A long prompt's prefill in the same step delays every decoding sequence, which
shows up as a spike in time-per-output-token (TPOT). **Chunked prefill** (Sarathi-Serve, arXiv 2403.02310) caps the
tokens per step and splits long prompts across steps; **disaggregated serving** (DistServe arXiv 2401.09670, Mooncake
arXiv 2407.00079) runs prefill and decode on separate GPUs and moves the KV cache between them. In 2026 vLLM also
disaggregates the *encoder* of multimodal models.

**The metrics interviewers expect:** TTFT (time to first token: queueing + prefill), TPOT or ITL (time per output token),
throughput (tokens/s across all users) and goodput (requests meeting their latency SLO). **The chart** runs the
simulator on the same 40 requests with static and continuous batching and compares throughput, mean latency and TTFT.

## S04 · Quantising the KV cache
paper: Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache", ICML 2024 | https://arxiv.org/abs/2402.02750
code: tiny_tf.inference.quantize_kv, tiny_tf.inference.dequantize_kv
exercise:
viz: kvquant
tier: explain and sketch

At long context the KV cache, not the weights, dominates the bytes read per decode step (Build an LLM, S07). Storing
it in **int8 or FP8** halves those bytes relative to bf16; 4-bit and 2-bit schemes go further. KIVI found that keys have
outlier **channels**, so they are best quantised per channel, while values are best quantised per token. DeepSeek-V4
stores most of its KV in FP8 (keeping the RoPE dimensions in bf16), and DeepSeek-V4.1-Flash's card reports FP4 KV.

`quantize_kv` is the simplest version: symmetric, per token, int8, with the scale chosen from the maximum absolute
value. The test bounds the error by half a quantisation step. **The chart** trades bytes per token against
reconstruction error and attention-output error for 8, 6, 4 and 3 bits.

## S05 · Speculative decoding
paper: Leviathan, Kalman & Matias, "Fast Inference from Transformers via Speculative Decoding", ICML 2023 | https://arxiv.org/abs/2211.17192
code: tiny_tf.inference.speculative_step, tiny_tf.inference.expected_tokens_per_round
exercise: t18_speculative
viz: speculative
tier: should code (the acceptance rule)

**The idea.** Decode is bandwidth-bound, so the target model checking **γ tokens at once** costs about the same as
generating one. A small, cheap **draft** proposes γ tokens; the target scores all of them in one forward pass; a
rejection rule accepts a prefix. Accepted tokens come almost for free.

**The acceptance rule that keeps the output exact.** For draft token x with draft probability q(x) and target
probability p(x): accept with probability min(1, p(x)/q(x)). At the first rejection, sample a replacement from the
normalised residual max(0, p − q) and stop. If every draft is accepted, sample one bonus token from the target. The
resulting tokens are distributed **exactly** as if the target had sampled alone: a lossless speed-up (the paper's
Theorem 1; also Chen et al. 2023, arXiv 2302.01318). With acceptance rate α, the expected tokens per target pass is
(1 − α^{γ+1}) / (1 − α).

**The 2026 family of drafters:**

* a separate small model;
* feature-level heads on the target (Medusa, EAGLE-1/2/3);
* **built-in multi-token-prediction modules** (DeepSeek-V3/V4, GLM-5): the MTP head trained for density doubles as a
  drafter;
* block-parallel drafters such as DFlash and DeepSeek's DSpark;
* draft-free n-gram and suffix decoding (good for repetitive code edits).

**Speculation fades at high load.** With large batches decode is no longer bandwidth-bound, so the verification is no
longer free. That's why serving systems turn it down under heavy traffic.

**Tests and chart.** A 20,000-sample statistical test confirms the accepted tokens follow the target distribution. The
chart shows speed-up against acceptance rate for γ = 1…8.

## S06 · Tiled attention with an online softmax (the FlashAttention algorithm)
paper: Dao, Fu, Ermon, Rudra & Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", NeurIPS 2022 | https://arxiv.org/abs/2205.14135
code: tiny_tf.inference.flash_attention, tiny_tf.inference.attention_hbm_bytes
exercise: t19_flash_attention
viz: flash
tier: should code (online softmax is a favourite)

**The problem.** Naive attention writes the T×T score matrix to GPU memory (HBM), reads it back for the softmax, and
writes and reads the probabilities again. At T = 8K that's 64M entries per head, so attention is bound by memory
traffic, not FLOPs.

**The trick: never materialise the matrix.** Process keys in blocks that fit in on-chip SRAM and keep, for each query
row, a running maximum m, a running denominator ℓ and a running output o. When a new block arrives with scores S:

```math
m'=\max(m,\ \mathrm{rowmax}(S)),\qquad \ell'=e^{m-m'}\ell+\textstyle\sum e^{S-m'},\qquad o'=e^{m-m'}o+e^{S-m'}V_{\text{block}}
```

and at the end divide o by ℓ. The result is **exact** (not an approximation) because rescaling by e^{m−m'} corrects
the earlier partial sums whenever a new maximum appears. Causal blocks that lie entirely in the future are skipped.

**2023–26.** FlashAttention-2 improved parallelism and work partitioning; **FlashAttention-3** (2024) used Hopper's
asynchronous tensor cores and FP8; **FlashAttention-4** (arXiv 2603.05451, MLSys 2026) targets Blackwell, is written in
CuTe-DSL, and skips the online-softmax rescaling unless the running maximum grows enough to threaten stability.
**FlashDecoding** splits the *key* dimension across thread blocks for single-query decode. The 2026 kernel languages
are Triton, CuTe-DSL and TileLang (which DeepSeek used for V4).

**Tests and chart.** `flash_attention` equals `sdpa` with the causal mask. The chart compares the estimated HBM bytes of
naive and tiled attention as context grows, for several tile sizes.

## S07 · Putting it together: what an engine does per step
paper: Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs", NeurIPS 2024 | https://arxiv.org/abs/2312.07104
code: tiny_tf.inference.PagedKVCache.fork
exercise:
viz:
tier: system design

One scheduler step of a 2026 engine:

1. admit waiting requests while KV blocks are free, preferring those whose prompt prefix is already cached;
2. build a mixed batch: decode tokens for running sequences, plus a chunk of prefill tokens within the step's token
   budget;
3. run the model with paged attention kernels (FlashAttention / FlashInfer) over the block tables, with FP8 or FP4
   weights and KV where supported;
4. verify speculative drafts (from MTP heads or a draft model) and append the accepted tokens;
5. stream tokens out, free the blocks of finished sequences, and **preempt** (swap out or recompute) the lowest-priority
   sequences if memory runs out.

**Hybrid models complicate prefix caching**: a recurrent layer's state isn't a list of per-token entries you can
truncate, so engines snapshot the state at block boundaries (vLLM added prefix caching for hybrid KDA/DeltaNet models
in 2026). **On device** (llama.cpp, ExecuTorch, LiteRT-LM, MLX) the same ideas appear at batch size 1: quantised
weights (GGUF k-quants, int4), quantised KV, memory-mapped weights, and speculative decoding with a tiny draft (week 25).
