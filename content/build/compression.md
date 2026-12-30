---
title: Model compression & efficient fine-tuning — quantisation, pruning, distillation, LoRA and QLoRA
goal: Make models smaller, faster and cheaper to adapt, from the bits up. Start with how numbers are stored, quantise a tensor by hand, run an integer-only layer the way a phone NPU or audio DSP does, train through quantisation, then the LLM-era methods (SmoothQuant, AWQ, rotations, GPTQ, MXFP4/NVFP4), pruning (magnitude, structured, 2:4, Wanda), distillation, low-rank factorisation, and finally LoRA, QLoRA and DoRA — each implemented in `tiny_tf.compress`, tested, and visualised by what it saves and what it costs.
---

## S01 · How numbers are stored: integers, fixed point and floating point
paper: Micikevicius et al., "FP8 Formats for Deep Learning", 2022 | https://arxiv.org/abs/2209.05433
code: tiny_tf.compress.cast, tiny_tf.compress.relative_spacing
exercise: t20_formats
viz: formats
tier: explain (every quantisation interview starts here)

**Integers.** b bits give 2^b codes. Unsigned: 0…2^b − 1. Signed **two's complement**: −2^(b−1)…2^(b−1) − 1 (int8:
−128…127), where the top bit has weight −2^(b−1), so addition works the same for signed and unsigned values.
**Fixed point** (the DSP world's Q-format) treats an integer as a number with an implied binary point: Q1.15 stores
values in [−1, 1) with 15 fractional bits. Multiplication doubles the fractional bits, so results are shifted back
(Week 21 D3).

**Floating point** stores sign, exponent and mantissa: value = (−1)^s · 2^(e − bias) · 1.m. The exponent bits set the
**range**, and the mantissa bits set the **precision**: the relative spacing between neighbouring values is about
2^−m everywhere in the range.

| Format | Sign/exp/mantissa | Max | Relative precision | Used for |
|---|---|---|---|---|
| FP32 | 1/8/23 | 3.4e38 | ~1e−7 | master weights, accumulators |
| FP16 | 1/5/10 | 65504 | ~1e−3 | inference; training needs loss scaling (small range) |
| BF16 | 1/8/7 | 3.4e38 | ~8e−3 | training default: FP32's range, less precision |
| FP8 E4M3 | 1/4/3 | 448 | ~0.06 | weights and activations (forward) |
| FP8 E5M2 | 1/5/2 | 57344 | ~0.12 | gradients (need range) |
| FP4 E2M1 | 1/2/1 | 6 | coarse: {0, 0.5, 1, 1.5, 2, 3, 4, 6} | weights/activations with block scales (S06) |
| INT8 | two's complement | 127·scale | uniform steps | integer inference (S02–S03) |

**The key difference:** an integer grid has **uniform absolute** steps; a float grid has **uniform relative** steps
(dense near zero, sparse far away). Neural-network values are roughly bell-shaped with occasional large outliers, which
is why the choice between INT8 and FP8 depends on the distribution.

## S02 · Quantising a tensor by hand: scale, zero-point, granularity and calibration
paper: Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018 | https://arxiv.org/abs/1712.05877
code: tiny_tf.compress.quant_params, tiny_tf.compress.quantize, tiny_tf.compress.dequantize, tiny_tf.compress.group_fake_quant, tiny_tf.compress.mse_clip
exercise: t21_quantize
viz: quantize
tier: code from memory

**Uniform affine quantisation** maps a real value x to an integer q with a **scale** s (step size) and a
**zero-point** z (the integer that represents real 0):

```math
q=\mathrm{clamp}\big(\mathrm{round}(x/s)+z,\ q_{\min},\ q_{\max}\big),\qquad \hat x=s\,(q-z)
```

* **Symmetric**: z = 0, s = max|x| / q_max. Simple, and the zero-point disappears from the integer math. Used for
  weights.
* **Asymmetric**: s = (max − min) / (q_max − q_min), z = round(q_min − min/s). Uses all codes for skewed ranges, such
  as activations after ReLU. Make sure 0 is exactly representable (zero padding must stay exact).

**Worked example (int8 symmetric).** Values [−0.6, 0.1, 1.27]: s = 1.27/127 = 0.01, so q = [−60, 10, 127] and x̂ is
exact here. A value 0.123 becomes round(12.3) = 12 → 0.12: error 0.003 ≤ s/2. Two error sources: **rounding** (at most
s/2) and **clipping** of values outside the range.

**Granularity: one scale for how many values?** Per **tensor** (one scale) is cheapest but one large row ruins precision
for all the others. Per **channel** (one scale per output row of a weight) is standard for weights. Per **group** (one
scale per 32–128 consecutive weights) is standard for 4-bit LLM weights: each group gets a range that fits it, at a cost
of 16 bits per group (0.125–0.5 extra bits per weight).

**Calibration: choosing the range.** Min–max is sensitive to a single outlier. A **percentile** (e.g. 99.99%) or an
**MSE search** over clipping thresholds trades a little clipping error for much finer steps on everything else, which
often helps at 4–8 bits. Activations are calibrated by running a few hundred representative inputs. For an audio model,
use real recordings across noise conditions, not silence.

## S03 · Integer-only inference: what actually runs on an NPU or DSP
paper: Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018 | https://arxiv.org/abs/1712.05877
code: tiny_tf.compress.int8_linear, tiny_tf.compress.quantize_multiplier, tiny_tf.compress.requantize
exercise: t22_int8_linear
viz: int8
tier: should code (embedded interviews)

With x = s_x·q_x and w = s_w·q_w (symmetric), a matrix product is

```math
y=s_x s_w\sum_k q_x[k]\,q_w[k]\quad\Longrightarrow\quad q_y=\mathrm{round}\Big(\frac{s_xs_w}{s_y}\cdot\underbrace{\textstyle\sum_k q_xq_w}_{\text{int32 accumulator}}\Big)
```

The inner sum is pure integer arithmetic (int8 × int8 products accumulated in **int32**, since a 4096-long dot product
of int8 values needs about 27 bits). The only real number left is the combined multiplier M = s_x·s_w / s_y, which the
hardware represents as a fixed-point integer **M₀** and a right **shift**: M ≈ M₀ · 2^−shift with M₀ in Q31. So
**requantisation** is a 32×32→64-bit multiply, a rounding right shift, adding the output zero-point and saturating to
int8. Biases are pre-quantised to int32 with scale s_x·s_w. This is how TFLite/LiteRT kernels, CMSIS-NN on Cortex-M,
and audio DSPs run quantised models.

**For audio and speech models** a common choice is **16-bit activations with 8-bit weights** (A16W8): audio signals and
recurrent states need more dynamic range than 8 bits gives, and NPUs such as Arm's Ethos-U support it (ExecuTorch exposes
it for Ethos-U targets).

**Test and chart.** The integer path must equal the float-rescaled reference exactly, and the chart shows the output
error in units of the output scale.

## S04 · Quantisation-aware training with the straight-through estimator
paper: Bengio, Léonard & Courville, "Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation", 2013 | https://arxiv.org/abs/1308.3432
code: tiny_tf.compress.ste_fake_quant, tiny_tf.compress.QATLinear
exercise: t23_qat
viz: qat
tier: explain and sketch

**Post-training quantisation (PTQ)** quantises a trained model with a little calibration data. At 8 bits that's
usually nearly lossless; at 4 bits and below, small models often lose noticeable accuracy. **QAT** trains (or fine-tunes)
with quantisation simulated in the forward pass, so the weights learn to sit where the grid can represent them.

**The obstacle:** round() has zero gradient almost everywhere. The **straight-through estimator** pretends it is the
identity in the backward pass: forward x̂ = s·round(x/s), backward ∂x̂/∂x = 1 (inside the clipping range). LSQ (Esser et al.
2020) also learns the scale itself.

**From paper to code.** `_STE` is a custom `autograd.Function` whose `forward` fake-quantises and whose `backward`
returns the incoming gradient unchanged. `QATLinear` subclasses `nn.Linear` and fake-quantises weights (per channel) and
activations in its `forward`, so it drops into any model.

**In 2025–26 QAT reached frontier LLMs**: Kimi K2 Thinking shipped INT4 weights from QAT, DeepSeek-V4 applied MXFP4 QAT
to its experts during post-training, and Apple's on-device model uses 2-bit-class QAT. When you control training, QAT is
how you reach very low bit-widths without large losses.

## S05 · LLM quantisation: outliers, SmoothQuant, AWQ, rotations and GPTQ
paper: Frantar, Ashkboos, Hoefler & Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", ICLR 2023 | https://arxiv.org/abs/2210.17323
code: tiny_tf.compress.smoothquant, tiny_tf.compress.awq_search, tiny_tf.compress.hadamard, tiny_tf.compress.gptq
exercise: t24_llm_ptq
viz: llmptq
tier: explain and sketch (GPTQ's update rule is a strong-candidate question)

**Why LLMs are hard to quantise.** Beyond about 6B parameters, a few hidden **channels** carry activation values 10–100×
larger than the rest (Dettmers et al., LLM.int8(), 2022). Per-tensor activation scales sized for them crush every other
channel into a couple of codes. Weights are well-behaved; activations aren't.

**Four ideas, in the order they appeared:**

* **SmoothQuant** (Xiao et al., ICML 2023): divide each input channel of the activations by a factor s_j and multiply
  the matching weight column by s_j, so XWᵀ is mathematically unchanged but the difficulty moves from activations to
  weights: s_j = max|X_j|^α / max|W_j|^{1−α}. That enables W8A8 inference.
* **AWQ** (Lin et al., MLSys 2024, best paper): for weight-only 4-bit, the ~1% of weights attached to large-activation
  channels matter most. Scale those weight columns **up** before quantising (and the activations down), choosing
  s = mean|X|^α by a small search that minimises the layer's output error.
* **Rotations** (QuaRot, arXiv 2404.00456; SpinQuant, arXiv 2405.16406): multiply activations by an orthogonal matrix such
  as a Hadamard matrix (and weights by its transpose). The outlier's energy spreads across all channels, and the product
  is unchanged.
* **GPTQ**: quantise the weight matrix one input column at a time and **compensate** for each column's rounding error by
  adjusting the not-yet-quantised columns, using the inverse of the layer's Hessian H = 2XᵀX (the Optimal Brain Surgeon
  update):

```math
\delta_j=\frac{w_j-\mathrm{quant}(w_j)}{[H^{-1}]_{jj}},\qquad W_{:,\,j:}\leftarrow W_{:,\,j:}-\delta_j\,[H^{-1}]_{j,\,j:}
```

It quantises a 175B model in a few GPU-hours, and llama.cpp's k-quants, AutoGPTQ and most 4-bit checkpoints build on
these ideas (week 23).

**Tests and chart.** GPTQ beats round-to-nearest on correlated inputs; AWQ beats plain group quantisation when one
channel has outliers; SmoothQuant keeps the product exact while shrinking the activation range; the Hadamard rotation
shrinks the max. The chart shows an activation matrix's per-channel max before and after smoothing and rotation.

## S06 · Block-scaled 4-bit formats: MXFP4 and NVFP4
paper: Rouhani et al., "Microscaling Data Formats for Deep Learning", 2023 | https://arxiv.org/abs/2310.10537
code: tiny_tf.compress.mx_quantize, tiny_tf.compress.nvfp4_quantize
exercise: t24_llm_ptq
viz: blockfp
tier: explain

**Hardware-native block scaling.** Instead of software group scales, the **OCP Microscaling (MX)** standard stores
blocks of **32** elements that share one 8-bit **power-of-two** scale (E8M0, renamed UE8M0 in MX v1.1, October 2026).
Elements are FP8, FP6, FP4 (E2M1) or INT8. **MXFP4** costs 4 + 8/32 = 4.25 bits per value. NVIDIA's **NVFP4** (Blackwell)
uses blocks of **16** with an **FP8 E4M3** scale, which can be any of FP8's values rather than only powers of two, plus one
FP32 per-tensor scale. Finer blocks and finer scales mean lower error, at 4.5 bits per value.

**Where they're used in 2025–26:** OpenAI's gpt-oss shipped MXFP4 expert weights; DeepSeek-V4 used MXFP4 QAT for experts;
Kimi K3 ships MXFP4 weights with MXFP8 activations; NVIDIA's Nemotron 3 models pre-trained in NVFP4. **The chart**
compares the error of INT4-per-group, MXFP4 and NVFP4 on the same weights.

## S07 · Pruning: magnitude, structured, 2:4 and Wanda
paper: Sun, Liu, Bair & Kolter, "A Simple and Effective Pruning Approach for Large Language Models" (Wanda), ICLR 2024 | https://arxiv.org/abs/2306.11695
code: tiny_tf.compress.magnitude_mask, tiny_tf.compress.channel_mask, tiny_tf.compress.two_four_mask, tiny_tf.compress.wanda_mask
exercise: t25_pruning
viz: pruning
tier: should code (masks); explain the rest

**Unstructured (magnitude) pruning** zeroes the smallest-magnitude weights (Han et al. 2015). Networks tolerate high
sparsity with fine-tuning, but scattered zeros rarely run faster on GPUs or NPUs without special kernels: the matrix
is still dense in memory.

**Structured pruning** removes whole channels, attention heads or layers, so the matrices actually shrink and every
runtime benefits. It costs more accuracy per parameter removed, so it's usually followed by fine-tuning or distillation
(NVIDIA's Minitron combined width/depth pruning with distillation).

**2:4 semi-structured sparsity**: in every group of 4 consecutive weights, exactly 2 are zero. NVIDIA tensor cores
(since Ampere) skip the zeros for up to 2× matrix-multiply throughput, and Arm's Ethos-U85 also supports 2/4 sparsity in
hardware.

**Wanda** prunes LLMs in one shot with no retraining and no Hessian: score each weight by |W_ij|·‖X_j‖₂ (the
weight times the norm of its input channel's activations) and remove the lowest scores **within each output row**. Like
AWQ, it recognises that small weights on huge-activation channels still matter. **SparseGPT** (Frantar & Alistarh 2023)
applies GPTQ-style error compensation to pruning.

**Tests and chart.** The 2:4 mask has exactly two survivors per group; Wanda keeps the outlier channel in every row
where magnitude pruning would drop it. The chart plots the layer's output error against sparsity for magnitude vs Wanda.

## S08 · Knowledge distillation
paper: Hinton, Vinyals & Dean, "Distilling the Knowledge in a Neural Network", 2015 | https://arxiv.org/abs/1503.02531
code: tiny_tf.compress.kd_loss
exercise: t26_distill_lowrank
viz: distill
tier: code from memory (the loss)

A small **student** learns from a large **teacher**'s full output distribution, not just the correct label. The
teacher's probabilities on the wrong classes ("dark knowledge": a 7 looks more like a 1 than like an 8) carry
information that one-hot labels don't.

```math
\mathcal L=\alpha\,T^2\,\mathrm{KL}\Big(\mathrm{softmax}\big(z_t/T\big)\,\Big\|\,\mathrm{softmax}\big(z_s/T\big)\Big)+(1-\alpha)\,\mathrm{CE}(z_s,\,y)
```

A **temperature** T > 1 softens both distributions so small probabilities matter; the **T²** factor keeps the gradient
scale independent of T. For LLMs: logit distillation (forward KL on the teacher's tokens), sequence-level distillation
(SFT on teacher outputs, as with DeepSeek-R1's distilled small models), and **on-policy distillation** (the student
generates and the teacher scores every token with reverse KL), which in 2025–26 became a core step for merging
specialist models (DeepSeek-V4, GLM-5).

## S09 · Low-rank factorisation
paper: Eckart & Young, "The approximation of one matrix by another of lower rank", Psychometrika 1936 | https://doi.org/10.1007/BF02288367
code: tiny_tf.compress.svd_compress
exercise: t26_distill_lowrank
viz: lowrank
tier: explain

The truncated SVD W ≈ U_r Σ_r V_rᵀ is the **best** rank-r approximation in Frobenius and spectral norm (Eckart–Young).
Replacing an m×n layer by two layers (m×r and r×n) cuts parameters and FLOPs when r < mn/(m+n). Pretrained weight
matrices are usually not low-rank, so this costs accuracy and needs fine-tuning. **Weight updates** during fine-tuning,
however, are often close to low-rank, which is exactly LoRA's premise (S10). **The chart** shows the singular-value
spectrum of a random matrix, of a low-rank-plus-noise matrix, and the reconstruction error vs rank.

## S10 · LoRA from scratch
paper: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022 | https://arxiv.org/abs/2106.09685
code: tiny_tf.compress.LoRALinear
exercise: t27_lora
viz: lora
tier: code from memory

**The idea.** Freeze the pretrained weight W₀ and learn a low-rank update ΔW = B·A with A ∈ ℝ^{r×in}, B ∈ ℝ^{out×r}
and r ≪ in, out:

```math
h=W_0x+\frac{\alpha}{r}\,BAx,\qquad A\sim\text{random},\ B=0\ \Rightarrow\ \Delta W=0\ \text{at the start}
```

Trainable parameters per layer fall from in·out to r·(in + out): for a 4096×4096 projection with r = 16, from 16.8M to
131K (0.8%). Optimiser state shrinks by the same factor, which is what makes fine-tuning a 7B model fit on one GPU.
Initialising B = 0 means training starts exactly at the pretrained model.

**Merging.** After training, W = W₀ + (α/r)BA can be folded into the weight: **zero inference overhead**. Or keep the
adapters separate and **swap** them per task or per user on one shared base model (multi-LoRA serving).

**Practical findings.** Apply LoRA to all linear layers (attention and MLP), not only q and v. The α/r scaling makes
the learning rate roughly independent of r. Thinking Machines' "LoRA Without Regret" (2025) reported that LoRA matches
full fine-tuning in many post-training settings when applied to all layers with an appropriately higher learning rate
(about 10×), and that even rank 1 suffices for RL, which carries little information per episode.

**From paper to code.** `LoRALinear` **wraps** an existing `nn.Linear` (composition, not inheritance), freezes its
parameters, adds `A` and `B`, and implements `merge`/`unmerge`. Tests: the output equals the base at initialisation;
merge and unmerge preserve the function; the trainable count is r·(in + out).

## S11 · QLoRA: fine-tuning on top of a 4-bit base, and DoRA
paper: Dettmers, Pagnoni, Holtzman & Zettlemoyer, "QLoRA: Efficient Finetuning of Quantized LLMs", NeurIPS 2023 | https://arxiv.org/abs/2305.14314
code: tiny_tf.compress.nf4_quantize, tiny_tf.compress.double_quantize, tiny_tf.compress.QLoRALinear, tiny_tf.compress.DoRALinear
exercise: t27_lora
viz: qlora
tier: explain and sketch

**QLoRA** stores the frozen base model in 4 bits and trains LoRA adapters in 16 bits on top. Gradients flow
*through* the dequantised base into the adapters. It made fine-tuning a 65B model possible on a single 48 GB GPU.
Three ingredients:

* **NF4 (NormalFloat4)**: 16 levels placed at **quantiles of a normal distribution**, because pretrained weights are
  roughly normal, so each level is used about equally often. Each block of 64 weights is scaled by its absmax into
  [−1, 1], then rounded to the nearest NF4 level.
* **Double quantisation**: the per-block FP32 absmax scales cost 32/64 = 0.5 bits per weight, so quantise *them* to 8
  bits in blocks of 256: about 0.127 bits per weight.
* **Paged optimisers**: optimiser states spill to CPU memory on demand to survive memory spikes.

**DoRA** (Liu et al., ICML 2024, arXiv 2402.09353) decomposes each weight into a **magnitude** (one learned scalar per
output row) and a **direction** updated by LoRA: W′ = m·(W₀ + BA)/‖W₀ + BA‖. Its analysis found full fine-tuning changes
direction and magnitude in a way LoRA alone can't easily mimic, and DoRA closes part of the gap at the same parameter
count. In `tiny_tf` it is a 6-line subclass of `LoRALinear`, the clearest example of reuse in this track.

**Tests and chart.** NF4 codes fit in 4 bits; double quantisation reconstructs the scales within 2%; DoRA equals the
base layer at initialisation. The chart shows the NF4 levels on a normal density next to uniform INT4 levels, and the
quantisation error of each on real-shaped weights.

## S12 · The compression pipeline and the scoreboard
paper: Han, Mao & Dally, "Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding", ICLR 2016 | https://arxiv.org/abs/1510.00149
code: tiny_tf.compress.fake_quant
exercise:
viz: compression_scoreboard
tier: system design

**Order of operations for shipping a model to a device:**

1. choose an efficient architecture first (GQA/MLA, small FFN, streaming-friendly blocks);
2. **distil** from a larger teacher;
3. **prune** structurally if latency matters (then fine-tune);
4. **quantise**: PTQ first, and QAT if accuracy drops too much at the target bit-width;
5. measure **on the target hardware**: size, latency percentiles, energy, and the task metric on real data (week 25).

For LLM adaptation: LoRA or QLoRA on the quantised base, then merge, or serve adapters per task.

**The scoreboard** applies each method to the same trained `tiny_tf` model and compares model size against
validation loss, so you can see which savings are nearly free (8-bit, 2:4 with fine-tuning, LoRA) and which cost
accuracy (aggressive unstructured pruning, 3-bit RTN).
