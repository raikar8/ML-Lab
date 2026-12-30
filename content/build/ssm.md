---
title: State Space Models → Mamba → hybrids, built step by step
goal: Understand and code the alternative to attention that keeps a constant-size memory, from a one-line recurrence a DSP engineer already knows, through S4's recurrence-or-convolution duality, Mamba's input-dependent "selective" scan, Mamba-2's equivalence with linear attention, the delta-rule layers in Qwen and Kimi models, to the hybrid stacks that ship in 2026. Every step plugs into the same `tiny_tf` model as the transformer track, so you can swap attention for Mamba and measure the difference.
---

## S01 · A linear recurrence, and why it can run in parallel
paper: Blelloch, "Prefix Sums and Their Applications", CMU tech report 1990 | https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf
code: tiny_tf.ssm.linear_recurrence, tiny_tf.ssm.parallel_scan
exercise: t12_scan
viz: scan
tier: should code

**Start from what you know.** A one-pole IIR filter (an exponential moving average) is a state space model with one
state: h_t = a·h_{t−1} + b·x_t, y_t = c·h_t. The state h is a running summary of the whole past, updated in O(1) per
sample, with O(1) memory: exactly what attention's KV cache is not.

**The objection: "recurrences are sequential, GPUs want parallel".** For a **linear** recurrence that's false.
Write each step as a pair (a_t, b_t) meaning "h ↦ a_t·h + b_t". Composing two steps gives another step of the same form:

```math
(a_1, b_1)\ \text{then}\ (a_2, b_2)\;=\;(a_1a_2,\ a_2b_1+b_2)
```

This combine is **associative**, so all prefixes can be computed with a **parallel scan** in log₂T rounds (Hillis &
Steele, or the work-efficient Blelloch scan). That single fact is why linear RNNs, S4, Mamba and linear attention can
train as fast as transformers. Nonlinear RNNs like LSTMs can't do this.

**From paper to code.** `linear_recurrence` is the obvious loop. `parallel_scan` doubles the reach each round: at round
r every position combines with the one 2^r back, using exactly the combine above. The test checks they agree.

**The chart** shows log₂T rounds against T sequential steps, and what the state "remembers" for different decay
values a: an exponentially decaying window, the SSM version of a receptive field.

## S02 · Continuous-time SSMs and discretisation
paper: Gu, Goel & Ré, "Efficiently Modeling Long Sequences with Structured State Spaces" (S4), ICLR 2022 | https://arxiv.org/abs/2111.00396
code: tiny_tf.ssm.discretize_zoh
exercise: t13_s4d
viz: discretize
tier: explain and sketch

**The model.** A linear time-invariant system with N internal states, the same object as in control theory and
analogue filter design:

```math
h'(t)=A\,h(t)+B\,u(t),\qquad y(t)=C\,h(t)+D\,u(t)
```

To run it on samples spaced Δ apart, **discretise** it. With a zero-order hold (input held constant between samples):

```math
\bar A=e^{\Delta A},\qquad \bar B=(\Delta A)^{-1}\left(e^{\Delta A}-I\right)\Delta B,\qquad h_t=\bar A\,h_{t-1}+\bar B\,u_t
```

For a diagonal A this is elementwise: Ā_n = exp(Δ·a_n), B̄_n = (exp(Δa_n) − 1)/a_n · b_n. The step size Δ is
**learned**: small Δ means slow-changing states that remember long, large Δ means the state follows the current input.
Negative real parts of A keep the system stable (|Ā| < 1), the same condition as poles inside the unit circle.

**Why S4 mattered.** Its HiPPO-based initialisation of A gives states that optimally summarise a long history. S4
was the first model to solve the Long Range Arena's 16K-step Path-X task. The diagonal simplification **S4D** (Gu et al.
2022, arXiv 2206.11893) keeps most of the quality with far simpler code, and that is what `tiny_tf` implements.

## S03 · S4D: the same layer as a recurrence and as a convolution
paper: Gu, Gupta, Goel & Ré, "On the Parameterization and Initialization of Diagonal State Space Models" (S4D), NeurIPS 2022 | https://arxiv.org/abs/2206.11893
code: tiny_tf.ssm.S4DLayer
exercise: t13_s4d
viz: s4d
tier: explain and sketch

**The duality.** Unroll the recurrence from h_{−1} = 0:

```math
y_t=\sum_{k=0}^{t} C\bar A^{k}\bar B\,u_{t-k}+D\,u_t\quad\Longrightarrow\quad y=K*u+Du,\qquad K_k=C\bar A^{k}\bar B
```

So a time-invariant SSM **is** a long convolution with kernel K (its impulse response). That gives two ways to run the
same parameters:

* **convolution mode** for training: compute K once, then use an FFT convolution in O(T log T), fully parallel;
* **recurrent mode** for inference: O(1) per new sample and constant memory, ideal for **streaming audio**.

**From paper to code.** `kernel(T)` builds K from powers of Ā (one row per channel); `forward_conv` multiplies FFTs
with zero-padding to 2T so the convolution is linear rather than circular, the classic DSP gotcha; `forward_recurrent`
runs the scan. The test checks both modes give the same output.

**The chart** plots the learned kernels (impulse responses) for a few channels and compares the cost of both modes
as T grows.

## S04 · Mamba: making the SSM selective
paper: Gu & Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", 2023 | https://arxiv.org/abs/2312.00752
code: tiny_tf.ssm.selective_scan, tiny_tf.ssm.selective_scan_parallel, tiny_tf.ssm.MambaMixer
exercise: t14_selective_scan
viz: selective
tier: should code (the scan); explain the block

**The limitation of S4.** Its Ā, B̄, C are the same at every step (time-invariant). It can't decide, based on
content, to *ignore* this token or *reset* its memory at that one, and it fails at "selective copying" and
induction-head tasks that attention solves easily.

**Mamba's change: make Δ, B and C functions of the input.**

```math
\Delta_t=\mathrm{softplus}(W_\Delta x_t),\quad B_t=W_Bx_t,\quad C_t=W_Cx_t,\qquad h_t=e^{\Delta_tA}\odot h_{t-1}+\Delta_tB_t\,x_t,\quad y_t=C_t\cdot h_t+Dx_t
```

A large Δ_t means "this token matters: overwrite the state with it"; Δ_t → 0 means "skip this token, keep the
memory". This is a learned, per-channel version of a gate, which is why Mamba is sometimes described as an RNN with
attention-like selectivity.

**The cost.** Because the parameters now change every step, the convolution trick (S03) no longer applies, since there
is no fixed kernel. Mamba uses the **parallel scan** (S01) instead, written as a fused GPU kernel that keeps the
expanded state in on-chip SRAM. That's the "hardware-aware" part of the paper.

**The Mamba block** (as in `MambaMixer`): input projection to two branches; one goes through a short **causal
depthwise convolution** (width 4) and SiLU, then the selective SSM; the other is a SiLU **gate**; the product goes
through the output projection. `MambaMixer` has the same signature as an attention layer and returns its own
`RecurrentState` cache (the conv buffer plus the SSM state), so `Block`, `DecoderLM` and `generate()` work unchanged.

**Tests and chart.** The sequential and parallel scans agree. Token-by-token decoding with the recurrent state equals
the full forward pass. The state's size stays **constant** however long the context grows: the chart puts it next to a
growing KV cache.

## S05 · Mamba-2: state space duality — an SSM is a form of linear attention
paper: Dao & Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality" (Mamba-2), ICML 2024 | https://arxiv.org/abs/2405.21060
code: tiny_tf.ssm.ssd_recurrent, tiny_tf.ssm.ssd_quadratic
exercise: t15_ssd
viz: ssd
tier: explain and sketch

**The simplification.** Mamba-2 restricts Ā to a **scalar** a_t per head (times the identity). Then unroll the
recurrence h_t = a_t·h_{t−1} + B_t x_tᵀ, y_t = C_tᵀh_t:

```math
y_t=\sum_{s\le t}\Big(\prod_{r=s+1}^{t}a_r\Big)\,(C_t\cdot B_s)\,x_s\quad\Longleftrightarrow\quad Y=\big(L\circ CB^\top\big)X,\qquad L_{ts}=\prod_{r=s+1}^{t}a_r\ (s\le t)
```

Read it as attention: C plays the query, B the key, x the value, and L is a causal mask with exponential **decay**.
So the same layer can run as a **recurrence** (linear time, constant memory) or as **masked "attention"** (quadratic,
but matrix-multiply friendly). Mamba-2's kernel splits the sequence into chunks: quadratic form inside a chunk,
recurrence between chunks. That runs on tensor cores and made Mamba-2 several times faster to train than Mamba-1.

**From paper to code.** `ssd_quadratic` builds L from a cumulative sum of log a (a product becomes a difference of
sums), multiplies by CBᵀ, and applies it to X. `ssd_recurrent` runs the scan. They must agree, and the exercise
proves it.

**What came next (2026).** **Mamba-3** (Lahoti, Li, Chen, Wang, Bick, Kolter, Dao & Gu, ICLR 2026, arXiv 2603.15569)
adds a more expressive exponential-trapezoidal discretisation, **complex-valued** state updates for state tracking, and
a multi-input multi-output (MIMO) form that adds compute without adding decode latency. With explicit B and C biases
it can drop the short convolution. It reports Mamba-2-level perplexity with half the state size.

## S06 · Linear attention and the delta rule (DeltaNet → Gated DeltaNet → Kimi Delta Attention)
paper: Yang, Kautz & Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule", ICLR 2025 | https://arxiv.org/abs/2412.06464
code: tiny_tf.ssm.linear_attention_recurrent, tiny_tf.ssm.linear_attention_parallel, tiny_tf.ssm.gated_delta_rule
exercise: t16_delta_rule
viz: delta
tier: explain and sketch

**Linear attention** (Katharopoulos et al. 2020, arXiv 2006.16236) drops the softmax. Then attention becomes a
running sum: S_t = S_{t−1} + k_t v_tᵀ, o_t = S_tᵀ q_t, a d_k × d_v **memory matrix** of constant size, the same
recurrent/parallel duality as Mamba-2 without decay.

**Its weakness: it only ever adds.** Writing a new value under a similar key piles on top of the old one, so retrieval
gets blurred as the context grows. The **delta rule** (DeltaNet; Schlag et al. 2021, parallelised by Yang et al.,
NeurIPS 2024, arXiv 2406.06484) first *reads* what the memory returns for k_t, then writes only the **error**:

```math
S_t=S_{t-1}+\beta_t\,k_t\big(v_t-S_{t-1}^\top k_t\big)^\top=(I-\beta_tk_tk_t^\top)\,S_{t-1}+\beta_t\,k_tv_t^\top
```

For a DSP engineer this is the **LMS / NLMS adaptive filter update**: the memory is a filter, k_t is the input, v_t is
the desired output, and β_t is the step size. **Gated DeltaNet** multiplies the state by a learned decay α_t ∈ (0, 1)
before the update, so it can also *forget*. **Kimi Delta Attention** (KDA, Kimi Linear, arXiv 2510.26692) makes that
gate per key channel (a diagonal matrix), giving finer control.

**Where they ship.** Qwen3-Next, the Qwen3.5 family and Qwen4 interleave Gated DeltaNet layers with full (gated)
attention at about 3:1, which is how Qwen3.5 gets to roughly 30 KiB of cache per token. Kimi Linear and Kimi K3 use KDA
with MLA layers.

**Tests.** α = 1 reduces Gated DeltaNet to DeltaNet; equal per-channel gates reduce KDA to Gated DeltaNet; β = 0
leaves the memory empty; and with β = 1 and a repeated key, the memory returns exactly the **last** value written.
That last test is the "replacement" property linear attention lacks.

## S07 · Hybrid stacks: a few attention layers, many recurrent ones
paper: Lieber et al., "Jamba: A Hybrid Transformer-Mamba Language Model", 2024 | https://arxiv.org/abs/2403.19887
code: tiny_tf.model.DecoderLM.make_blocks, tiny_tf.ssm.RecurrentState
exercise:
viz: hybrid
tier: explain and sketch

**The 2025–26 consensus.** Pure recurrent models are cheap but weaker at exact recall from far back; pure attention is
strong but its cache grows with context. **Hybrids** use mostly recurrent layers and keep a few full-attention layers
for precise retrieval:

* Jamba (AI21, 2024): Mamba + attention at about 7:1, with MoE.
* NVIDIA's Nemotron-H and Nemotron 3 models: Mamba-2 layers with a small fraction of attention layers.
* Qwen3-Next / Qwen3.5 / Qwen4: Gated DeltaNet : gated attention = 3 : 1.
* Kimi Linear / K3: KDA layers interleaved with MLA.
* MiniMax-01 / M1: lightning (linear) attention with 1 softmax layer in 8, before MiniMax's later moves (week 11).

**In `tiny_tf`** a hybrid is one config string: `ModelConfig(n_layers=8, layer_pattern="MMMA")` builds Mamba,
Mamba, Mamba, attention, repeated. `make_blocks` swaps the attention class for `MambaMixer` on "M" layers, using
the same `Block`, model, cache list and `generate()`. Decoding with a mixed cache (KV caches on "A" layers, recurrent
states on "M" layers) equals the full forward pass.

**The chart** shows cache memory against context for all-attention, 3:1 and all-Mamba stacks of the same size: the
hybrid's cache grows at a quarter of the rate, and the all-recurrent one is flat.

## S08 · Why this matters for audio and on-device
paper: Goel, Gu, Donahue & Ré, "It's Raw! Audio Generation with State-Space Models" (SaShiMi), ICML 2022 | https://arxiv.org/abs/2202.09729
code: tiny_tf.ssm.S4DLayer.forward_recurrent
exercise:
viz:
tier: interview angle

* **Streaming.** A recurrent layer processes one frame at a time with fixed memory and fixed latency: no growing
  cache, no look-ahead. That's the real-time audio constraint (week 21 D5, week 25 D4).
* **Long raw-audio contexts.** At 16 kHz a 10-second clip is 160,000 samples: quadratic attention is hopeless, while a
  convolution-mode SSM trains in O(T log T). SaShiMi (2022) generated raw audio with S4.
* **Speech models in 2025–26** increasingly use hybrid or recurrent blocks for streaming ASR and enhancement, and
  Qwen3.5's small on-device models already contain linear-attention layers.
* **Interview framing.** Compare by **state size** (constant vs O(T)), **training parallelism** (scan or chunked
  matmul vs full matmul), and **recall** (attention wins on exact retrieval, which is why hybrids keep some
  attention).
