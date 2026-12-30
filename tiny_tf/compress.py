"""Model compression and efficient fine-tuning, one increment at a time.

    number formats       fp32/bf16/fp16 (torch), FP8 E4M3/E5M2 (OCP FP8, torch.float8_*), FP4 E2M1 (OCP MX v1.0)
    affine quantisation  q = clamp(round(x/s) + z); per-tensor / per-channel / per-group; calibration
                         (Jacob et al., CVPR 2018, arXiv 1712.05877; Nagel et al. white paper, arXiv 2106.08295)
    integer inference    int8 × int8 → int32 accumulate → requantise with a fixed-point multiplier (M0, shift)
    QAT                  fake quantisation with the straight-through estimator (Bengio et al. 2013, arXiv 1308.3432)
    LLM PTQ              SmoothQuant (arXiv 2211.10438), AWQ-style activation-aware scaling (arXiv 2306.00978),
                         Hadamard rotation (QuaRot, arXiv 2404.00456), GPTQ (arXiv 2210.17323)
    block formats        MXFP4 (32-element blocks, power-of-two scale), NVFP4 (16-element blocks, FP8 E4M3 scale)
    pruning              magnitude, structured channels, 2:4 semi-structured, Wanda (arXiv 2306.11695)
    distillation         Hinton, Vinyals & Dean 2015, arXiv 1503.02531
    low rank / adapters  SVD; LoRA (arXiv 2106.09685); QLoRA NF4 + double quantisation (arXiv 2305.14314);
                         DoRA (arXiv 2402.09353)
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------- 1. number formats
FP4_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])            # magnitudes; sign is separate


def cast(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """Round x to a format and back to fp32 (simulated quantisation of the *values*)."""
    if fmt == "fp32":
        return x.float()
    if fmt in ("bf16", "fp16"):
        return x.to(torch.bfloat16 if fmt == "bf16" else torch.float16).float()
    if fmt == "fp8_e4m3":
        return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    if fmt == "fp8_e5m2":
        return x.clamp(-57344, 57344).to(torch.float8_e5m2).float()
    if fmt == "fp4_e2m1":
        mag = x.abs().clamp(max=6.0)
        idx = (mag[..., None] - FP4_E2M1).abs().argmin(-1)
        return torch.sign(x) * FP4_E2M1[idx]
    raise ValueError(fmt)


def relative_spacing(fmt: str, values: torch.Tensor) -> torch.Tensor:
    """|cast(x) − x| / |x| over sample values: where on the number line a format is precise."""
    return (cast(values, fmt) - values).abs() / values.abs().clamp_min(1e-30)


# ---------------------------------------------------------------- 2. affine quantisation
def qrange(bits: int, signed: bool):
    return (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)


def quant_params(x: torch.Tensor, bits: int = 8, symmetric: bool = True, dim: int | None = None,
                 clip: torch.Tensor | float | None = None):
    """Scale and zero-point. dim=None: per tensor; dim=k: one (scale, zero) per slice along k (per channel)."""
    if dim is None:
        lo, hi = x.min(), x.max()
    else:
        flat = x.transpose(0, dim).reshape(x.shape[dim], -1)
        lo, hi = flat.min(1).values, flat.max(1).values
    if clip is not None:
        lo, hi = torch.maximum(lo, -torch.as_tensor(clip)), torch.minimum(hi, torch.as_tensor(clip))
    if symmetric:
        qmin, qmax = qrange(bits, True)
        scale = torch.maximum(hi.abs(), lo.abs()).clamp_min(1e-12) / qmax
        zero = torch.zeros_like(scale)
    else:
        qmin, qmax = qrange(bits, False)
        lo, hi = torch.minimum(lo, torch.zeros_like(lo)), torch.maximum(hi, torch.zeros_like(hi))   # 0 exactly representable
        scale = (hi - lo).clamp_min(1e-12) / (qmax - qmin)
        zero = torch.round(qmin - lo / scale)
    return scale, zero


def _bcast(t: torch.Tensor, x: torch.Tensor, dim: int | None):
    if dim is None or t.ndim == 0:
        return t
    shape = [1] * x.ndim
    shape[dim] = -1
    return t.view(shape)


def quantize(x, scale, zero, bits=8, symmetric=True, dim=None):
    qmin, qmax = qrange(bits, symmetric)
    return torch.clamp(torch.round(x / _bcast(scale, x, dim)) + _bcast(zero, x, dim), qmin, qmax)


def dequantize(q, scale, zero, dim=None):
    return (q - _bcast(zero, q, dim)) * _bcast(scale, q, dim)


def fake_quant(x, bits=8, symmetric=True, dim=None, clip=None):
    s, z = quant_params(x, bits, symmetric, dim, clip)
    return dequantize(quantize(x, s, z, bits, symmetric, dim), s, z, dim)


def group_fake_quant(w: torch.Tensor, bits: int = 4, group: int = 128) -> torch.Tensor:
    """Per-group symmetric quantisation along the input dimension (rows of `group` weights share a scale)."""
    out_f, in_f = w.shape
    g = w.reshape(out_f, in_f // group, group)
    return fake_quant(g.reshape(-1, group), bits, True, dim=0).reshape(out_f, in_f)


def mse_clip(x: torch.Tensor, bits: int = 8, grid: int = 50) -> float:
    """Calibration by search: the clipping threshold that minimises quantisation MSE."""
    m = x.abs().max().item()
    best, best_c = float("inf"), m
    for c in torch.linspace(0.1 * m, m, grid).tolist():
        err = (fake_quant(x, bits, True, clip=c) - x).pow(2).mean().item()
        if err < best:
            best, best_c = err, c
    return best_c


# ---------------------------------------------------------------- 3. integer-only inference
def quantize_multiplier(real: float) -> tuple[int, int]:
    """Represent a real multiplier in (0, 1) as M0 · 2^(−shift) with M0 a Q31 integer (as in TFLite/CMSIS-NN)."""
    if real <= 0:
        return 0, 0
    shift = 0
    while real < 0.5:
        real *= 2
        shift += 1
    m0 = int(round(real * (1 << 31)))
    if m0 == (1 << 31):
        m0 //= 2
        shift -= 1
    return m0, shift + 31


def requantize(acc: torch.Tensor, m0: int, shift: int, out_zero: int = 0, bits: int = 8) -> torch.Tensor:
    """int32 accumulator → int8 output: (acc · M0) >> shift with round-to-nearest, plus the output zero-point."""
    prod = acc.to(torch.int64) * m0
    rounded = (prod + (1 << (shift - 1))) >> shift
    qmin, qmax = qrange(bits, True)
    return torch.clamp(rounded + out_zero, qmin, qmax).to(torch.int32)


def int8_linear(x_q, w_q, x_scale, w_scale, out_scale, bias_q=None):
    """Symmetric int8 GEMM: int32 accumulation, then one fixed-point requantisation (real = s_x s_w / s_out)."""
    acc = x_q.to(torch.int32) @ w_q.to(torch.int32).T
    if bias_q is not None:
        acc = acc + bias_q
    m0, shift = quantize_multiplier(float(x_scale * w_scale / out_scale))
    return requantize(acc, m0, shift)


# ---------------------------------------------------------------- 4. QAT
class _STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bits, symmetric, dim):
        return fake_quant(x, bits, symmetric, dim)

    @staticmethod
    def backward(ctx, g):
        return g, None, None, None                                   # straight-through: d round(x)/dx ≈ 1


def ste_fake_quant(x, bits=8, symmetric=True, dim=None):
    return _STE.apply(x, bits, symmetric, dim)


class QATLinear(nn.Linear):
    """Linear layer that trains through fake-quantised weights (per output channel) and activations."""

    def __init__(self, in_f, out_f, w_bits=4, a_bits=8, bias=True):
        super().__init__(in_f, out_f, bias)
        self.w_bits, self.a_bits = w_bits, a_bits

    def forward(self, x):
        return F.linear(ste_fake_quant(x, self.a_bits), ste_fake_quant(self.weight, self.w_bits, True, 0), self.bias)


# ---------------------------------------------------------------- 5. LLM-era PTQ
def smoothquant(x: torch.Tensor, w: torch.Tensor, alpha: float = 0.5):
    """Migrate activation outliers into weights: s_j = max|X_j|^α / max|W_j|^(1−α); X' = X/s, W' = W·s (per input j).
    X'W'ᵀ = XWᵀ exactly, but X' is far easier to quantise."""
    s = x.abs().amax(0).clamp_min(1e-5) ** alpha / w.abs().amax(0).clamp_min(1e-5) ** (1 - alpha)
    return x / s, w * s, s


def awq_search(w: torch.Tensor, x: torch.Tensor, bits: int = 4, group: int = 32, grid: int = 20):
    """Activation-aware scaling: s = mean|X_j|^α; quantise W·s, divide back; pick α minimising ‖XWᵀ − X(Q(W·s)/s)ᵀ‖."""
    act = x.abs().mean(0).clamp_min(1e-6)
    ref = x @ w.T
    best = (float("inf"), 0.0, None)
    for a in torch.linspace(0, 1, grid).tolist():
        s = act ** a
        s = s / (s.max() * s.min()).sqrt()
        wq = group_fake_quant(w * s, bits, group) / s
        err = (x @ wq.T - ref).pow(2).mean().item()
        if err < best[0]:
            best = (err, a, wq)
    return best[2], best[1]


def hadamard(n: int) -> torch.Tensor:
    """Normalised Sylvester Hadamard matrix (n a power of two): orthogonal, entries ±1/√n."""
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(n)


def gptq(w: torch.Tensor, x: torch.Tensor, bits: int = 4, damp: float = 0.01) -> torch.Tensor:
    """GPTQ for one layer (no blocking/lazy batching): quantise one input column at a time and spread its rounding
    error over the not-yet-quantised columns using the inverse Hessian H = 2XᵀX (Optimal Brain Surgeon update)."""
    W = w.clone().float()
    H = 2 * x.T @ x
    H += damp * torch.diag(H).mean() * torch.eye(H.shape[0])
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    scale, _ = quant_params(W, bits, True, dim=0)                    # per-output-row scales fixed up front
    qmin, qmax = qrange(bits, True)
    Q = torch.zeros_like(W)
    for j in range(W.shape[1]):
        col = W[:, j]
        q = torch.clamp(torch.round(col / scale), qmin, qmax) * scale
        Q[:, j] = q
        err = (col - q) / Hinv[j, j]
        W[:, j:] -= err[:, None] * Hinv[j, j:][None, :]
    return Q


def mx_quantize(x: torch.Tensor, block: int = 32, elem: str = "fp4_e2m1") -> torch.Tensor:
    """MX block format: each block of `block` values shares a power-of-two (E8M0) scale chosen so the block max fits
    the element format's max (6.0 for FP4 E2M1)."""
    emax = 6.0 if elem == "fp4_e2m1" else 448.0
    flat = x.reshape(-1, block)
    amax = flat.abs().amax(1, keepdim=True).clamp_min(1e-30)
    scale = 2.0 ** torch.ceil(torch.log2(amax / emax))
    return (cast(flat / scale, elem) * scale).reshape(x.shape)


def nvfp4_quantize(x: torch.Tensor, block: int = 16) -> torch.Tensor:
    """NVFP4: 16-element blocks, FP8 E4M3 block scale (finer than a power of two) times one fp32 tensor scale."""
    flat = x.reshape(-1, block)
    tensor_scale = flat.abs().max().clamp_min(1e-30) / (6.0 * 448.0)
    block_scale = cast(flat.abs().amax(1, keepdim=True) / 6.0 / tensor_scale, "fp8_e4m3").clamp_min(1e-30)
    s = block_scale * tensor_scale
    return (cast(flat / s, "fp4_e2m1") * s).reshape(x.shape)


# ---------------------------------------------------------------- 6. pruning
def magnitude_mask(w: torch.Tensor, sparsity: float) -> torch.Tensor:
    k = int(sparsity * w.numel())
    if k == 0:
        return torch.ones_like(w, dtype=torch.bool)
    thresh = w.abs().flatten().kthvalue(k).values
    return w.abs() > thresh


def channel_mask(w: torch.Tensor, keep: int) -> torch.Tensor:
    """Structured pruning: keep the `keep` output rows with the largest L2 norm (actually shrinks the matrix)."""
    idx = w.norm(dim=1).topk(keep).indices
    m = torch.zeros(w.shape[0], dtype=torch.bool)
    m[idx] = True
    return m


def two_four_mask(w: torch.Tensor) -> torch.Tensor:
    """2:4 semi-structured sparsity: in every group of 4 consecutive weights keep the 2 largest (NVIDIA Ampere+)."""
    g = w.reshape(-1, 4)
    keep = g.abs().topk(2, dim=1).indices
    m = torch.zeros_like(g, dtype=torch.bool).scatter_(1, keep, True)
    return m.reshape(w.shape)


def wanda_mask(w: torch.Tensor, x: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Wanda: score |W_ij|·‖X_j‖₂ and prune the lowest scores *within each output row* — no retraining, no Hessian."""
    score = w.abs() * x.norm(dim=0)[None, :]
    k = int(sparsity * w.shape[1])
    if k == 0:
        return torch.ones_like(w, dtype=torch.bool)
    drop = score.topk(k, dim=1, largest=False).indices
    return torch.ones_like(w, dtype=torch.bool).scatter_(1, drop, False)


# ---------------------------------------------------------------- 7. distillation and low rank
def kd_loss(student_logits, teacher_logits, temperature: float = 2.0, labels=None, alpha: float = 0.5):
    """α·T²·KL(softmax(t/T) ‖ softmax(s/T)) + (1−α)·CE(s, labels). The T² keeps gradient scale independent of T."""
    soft = F.kl_div(F.log_softmax(student_logits / temperature, -1), F.log_softmax(teacher_logits / temperature, -1),
                    log_target=True, reduction="batchmean") * temperature ** 2
    if labels is None:
        return soft
    return alpha * soft + (1 - alpha) * F.cross_entropy(student_logits, labels)


def svd_compress(w: torch.Tensor, rank: int):
    """Best rank-r approximation (Eckart–Young): W ≈ (U_r Σ_r)(V_rᵀ) — two thin matrices, r·(m+n) parameters."""
    U, S, Vh = torch.linalg.svd(w, full_matrices=False)
    return U[:, :rank] * S[:rank], Vh[:rank]


# ---------------------------------------------------------------- 8. LoRA, QLoRA, DoRA
class LoRALinear(nn.Module):
    """y = W₀x + (α/r)·B A x, with W₀ frozen, A (r×in) random, B (out×r) zero, so training starts exactly at W₀."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.scaling = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.merged = False

    def delta(self) -> torch.Tensor:
        return self.scaling * self.B @ self.A

    def forward(self, x):
        y = self.base(x)
        return y if self.merged else y + self.scaling * (x @ self.A.T) @ self.B.T

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += self.delta()
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= self.delta()
            self.merged = False


NF4 = torch.tensor([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
                    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                    0.7229568362236023, 1.0])          # QLoRA's NormalFloat4 levels (as shipped in bitsandbytes)


def nf4_quantize(w: torch.Tensor, block: int = 64):
    """Per-block absmax scaling to [−1, 1], then the nearest NF4 level: returns (4-bit codes, fp32 absmax per block)."""
    flat = w.reshape(-1, block)
    absmax = flat.abs().amax(1, keepdim=True).clamp_min(1e-12)
    codes = ((flat / absmax)[..., None] - NF4).abs().argmin(-1).to(torch.uint8)
    return codes, absmax.squeeze(1)


def nf4_dequantize(codes, absmax, shape):
    return (NF4[codes.long()] * absmax[:, None]).reshape(shape)


def double_quantize(absmax: torch.Tensor, block: int = 256):
    """QLoRA's double quantisation: quantise the fp32 block scales themselves to 8 bits in blocks of 256
    (≈ 0.5 → 0.127 bits per parameter of scale overhead for 64-element blocks)."""
    mean = absmax.mean()
    c = absmax - mean
    pad = (-c.numel()) % block
    flat = F.pad(c, (0, pad)).reshape(-1, block)
    s = flat.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    q = torch.clamp(torch.round(flat / s), -127, 127).to(torch.int8)
    return q, s.squeeze(1), mean, absmax.numel()


def double_dequantize(q, s, mean, n):
    return (q.float() * s[:, None]).reshape(-1)[:n] + mean


class QLoRALinear(nn.Module):
    """A frozen NF4-quantised base weight (dequantised on the fly) plus a trainable LoRA adapter in higher precision."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, block: int = 64):
        super().__init__()
        self.shape = base.weight.shape
        codes, absmax = nf4_quantize(base.weight.detach(), block)
        self.register_buffer("codes", codes)
        self.register_buffer("absmax", absmax)
        self.bias = None if base.bias is None else nn.Parameter(base.bias.detach().clone(), requires_grad=False)
        self.scaling = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def weight(self):
        return nf4_dequantize(self.codes, self.absmax, self.shape)

    def forward(self, x):
        return F.linear(x, self.weight(), self.bias) + self.scaling * (x @ self.A.T) @ self.B.T


class DoRALinear(LoRALinear):
    """DoRA: W' = m · (W₀ + ΔW) / ‖W₀ + ΔW‖_c — a learned magnitude per output row times a LoRA-updated direction.
    With ΔW = 0 and m = ‖W₀‖ it equals the base layer."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__(base, r, alpha)
        self.m = nn.Parameter(base.weight.detach().norm(dim=1))

    def forward(self, x):
        v = self.base.weight + self.delta()
        w = self.m[:, None] * v / v.norm(dim=1, keepdim=True)
        return F.linear(x, w, self.base.bias)
