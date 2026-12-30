"""State space models and their linear-attention relatives, one increment at a time.

    linear_recurrence / parallel_scan     h_t = a_t·h_{t−1} + b_t, sequential and as a log-depth associative scan
    discretize_zoh                        zero-order hold: Ā = exp(ΔA), B̄ = (ΔA)⁻¹(exp(ΔA) − I)·ΔB   (diagonal A)
    S4DLayer                              diagonal SSM (Gu et al. 2022, arXiv 2206.11893; S4: arXiv 2111.00396):
                                          the same layer runs as a recurrence (streaming) or a convolution (training)
    selective_scan / MambaMixer           Mamba (Gu & Dao 2023, arXiv 2312.00752): Δ, B, C depend on the input
    ssd_recurrent / ssd_quadratic         Mamba-2's state space duality (Dao & Gu 2024, arXiv 2405.21060):
                                          scalar-decay SSM == masked linear attention with a decay matrix
    linear_attention_*                    Katharopoulos et al. 2020, arXiv 2006.16236
    delta_rule / gated_delta_rule / kda   DeltaNet (arXiv 2406.06484), Gated DeltaNet (arXiv 2412.06464),
                                          Kimi Delta Attention (Kimi Linear, arXiv 2510.26692)

Shapes use (B, T, …) with time on dim 1.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .attention import Attention
from .registry import ATTENTION


# ---------------------------------------------------------------- 1. linear recurrences and scans
def linear_recurrence(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
    """h_t = a_t ⊙ h_{t−1} + b_t for t = 0…T−1 (time on dim 1). Returns all h_t."""
    h = torch.zeros_like(b[:, 0]) if h0 is None else h0
    out = []
    for t in range(b.shape[1]):
        h = a[:, t] * h + b[:, t]
        out.append(h)
    return torch.stack(out, dim=1)


def parallel_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Same result in log₂T steps (Hillis–Steele). The combine of (a₁, b₁) then (a₂, b₂) is (a₁a₂, a₂b₁ + b₂):
    associative, so prefixes can be combined in any grouping — this is what GPU 'parallel scan' kernels exploit."""
    a, b = a.clone(), b.clone()
    T, step = b.shape[1], 1
    while step < T:
        a_prev = torch.ones_like(a); b_prev = torch.zeros_like(b)
        a_prev[:, step:], b_prev[:, step:] = a[:, :-step], b[:, :-step]
        b = a * b_prev + b
        a = a * a_prev
        step *= 2
    return b


# ---------------------------------------------------------------- 2. continuous → discrete
def discretize_zoh(A: torch.Tensor, B: torch.Tensor, delta: torch.Tensor):
    """Zero-order hold for a *diagonal* A (elementwise): Ā = exp(ΔA), B̄ = (exp(ΔA) − 1)/A · B."""
    dA = delta * A
    A_bar = torch.exp(dA)
    B_bar = (A_bar - 1) / A * B
    return A_bar, B_bar


# ---------------------------------------------------------------- 3. S4D: recurrence ⇔ convolution
class S4DLayer(nn.Module):
    """d independent channels, each a linear SSM with N diagonal (real, negative) states.

    recurrent:   h_t = Ā h_{t−1} + B̄ u_t,  y_t = Re(C·h_t) + D u_t      O(T) time, O(N) memory — streaming
    convolution: y = K * u + D u,  K_k = Σ_n C_n Ā_n^k B̄_n             parallel over T — training
    """

    def __init__(self, d: int, n_state: int = 16, dt_min: float = 1e-3, dt_max: float = 1e-1):
        super().__init__()
        self.log_neg_A = nn.Parameter(torch.log(0.5 * torch.ones(d, n_state) + torch.arange(n_state)))  # S4D-Lin-ish
        self.B = nn.Parameter(torch.ones(d, n_state))
        self.C = nn.Parameter(torch.randn(d, n_state) / math.sqrt(n_state))
        self.D = nn.Parameter(torch.ones(d))
        self.log_dt = nn.Parameter(torch.rand(d, 1) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))

    def discrete(self):
        A = -torch.exp(self.log_neg_A)
        return discretize_zoh(A, self.B, torch.exp(self.log_dt))

    def forward_recurrent(self, u: torch.Tensor) -> torch.Tensor:          # u: (B, T, d)
        A_bar, B_bar = self.discrete()
        h = linear_recurrence(A_bar.expand(u.shape[0], u.shape[1], *A_bar.shape),
                              B_bar * u[..., None])                       # (B, T, d, N)
        return (h * self.C).sum(-1) + self.D * u

    def kernel(self, T: int) -> torch.Tensor:                              # (d, T)
        A_bar, B_bar = self.discrete()
        powers = A_bar[..., None] ** torch.arange(T, dtype=A_bar.dtype)    # (d, N, T)
        return (self.C[..., None] * B_bar[..., None] * powers).sum(1)

    def forward_conv(self, u: torch.Tensor) -> torch.Tensor:
        T = u.shape[1]
        K = self.kernel(T)
        n = 2 * T                                                           # zero-pad: linear, not circular, conv
        y = torch.fft.irfft(torch.fft.rfft(u.transpose(1, 2), n) * torch.fft.rfft(K, n), n)[..., :T]
        return y.transpose(1, 2) + self.D * u

    forward = forward_conv


# ---------------------------------------------------------------- 4. Mamba: the selective scan
def selective_scan(x, delta, A, B, C, D, h0=None, return_state=False):
    """Mamba's S6 recurrence. x, delta: (Bt, T, d); A: (d, N); B, C: (Bt, T, N); D: (d,).

        h_t = exp(Δ_t A) ⊙ h_{t−1} + (Δ_t B_t) x_t        (Δ, B, C depend on the input: 'selective')
        y_t = C_t · h_t + D x_t
    """
    a = torch.exp(delta[..., None] * A)                                     # (Bt, T, d, N)
    b = (delta * x)[..., None] * B[:, :, None, :]
    h = linear_recurrence(a, b, h0)
    y = (h * C[:, :, None, :]).sum(-1) + D * x
    return (y, h[:, -1]) if return_state else y


def selective_scan_parallel(x, delta, A, B, C, D):
    a = torch.exp(delta[..., None] * A)
    b = (delta * x)[..., None] * B[:, :, None, :]
    h = parallel_scan(a, b)
    return (h * C[:, :, None, :]).sum(-1) + D * x


class RecurrentState:
    """Decode cache for recurrent mixers: a constant-size state instead of a growing KV cache."""

    def __init__(self):
        self.conv = None     # last (d_conv − 1) inputs of the causal convolution
        self.ssm = None      # (B, d_inner, N)
        self.pos = None

    def __len__(self):
        return 0 if self.pos is None else int(self.pos[-1]) + 1

    def next_position(self) -> int:
        return len(self)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.conv, self.ssm) if t is not None)


@ATTENTION.register("mamba")
class MambaMixer(Attention):
    """A Mamba block's mixer, usable wherever an attention layer is (same signature, its own cache).

    x → in_proj → (u, z);  u → causal depthwise conv1d → SiLU → selective SSM;  y = SSM(u) ⊙ SiLU(z) → out_proj
    """

    def __init__(self, cfg, pos=None):
        super().__init__(cfg, pos)
        d, self.d_inner, self.N, self.k = cfg.d_model, cfg.ssm_expand * cfg.d_model, cfg.d_state, cfg.d_conv
        self.dt_rank = max(1, d // 16)
        self.in_proj = nn.Linear(d, 2 * self.d_inner, bias=False)
        self.conv = nn.Conv1d(self.d_inner, self.d_inner, self.k, groups=self.d_inner, padding=self.k - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.N, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.N + 1).float()).repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d, bias=False)

    def new_cache(self):
        return RecurrentState()

    def forward(self, x, positions=None, cache=None):
        T = x.shape[1]
        u, z = self.in_proj(x).chunk(2, dim=-1)                              # (B, T, d_inner) each
        u_t = u.transpose(1, 2)                                              # (B, d_inner, T)
        if cache is not None and cache.conv is not None:
            u_t = torch.cat([cache.conv, u_t], dim=2)                        # prepend remembered inputs
            u_c = F.conv1d(u_t, self.conv.weight, self.conv.bias, groups=self.d_inner)[..., -T:]
        else:
            u_c = self.conv(u_t)[..., :T]                                    # causal: drop the right padding
        if cache is not None:
            keep = self.k - 1
            pad = F.pad(u_t, (max(0, keep - u_t.shape[2]), 0))
            cache.conv = pad[..., -keep:].detach()
        u = F.silu(u_c.transpose(1, 2))
        dt, Bm, Cm = self.x_proj(u).split([self.dt_rank, self.N, self.N], dim=-1)
        delta = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log)
        y, h = selective_scan(u, delta, A, Bm, Cm, self.D, None if cache is None else cache.ssm, return_state=True)
        if cache is not None:
            cache.ssm = h.detach()
            cache.pos = positions
        return self.out_proj(y * F.silu(z))


# ---------------------------------------------------------------- 5. Mamba-2's duality
def ssd_recurrent(x, a, B, C):
    """Scalar-decay SSM per head. x: (Bt, T, P) values, a: (Bt, T) decay in (0, 1], B, C: (Bt, T, N).
    h_t = a_t h_{t−1} + B_t x_tᵀ  (N × P);  y_t = C_tᵀ h_t."""
    h = linear_recurrence(a[..., None, None].expand(*a.shape, B.shape[-1], x.shape[-1]),
                          B[..., :, None] * x[..., None, :])
    return torch.einsum("btn,btnp->btp", C, h)


def ssd_quadratic(x, a, B, C):
    """The same output as 'attention': y = (L ∘ C Bᵀ) x with L_{ts} = ∏_{r=s+1..t} a_r for s ≤ t, else 0."""
    log_a = torch.log(a)
    cum = torch.cumsum(log_a, dim=1)
    L = torch.exp(cum[:, :, None] - cum[:, None, :])                         # ∏_{r=s+1..t} a_r
    L = L * torch.tril(torch.ones(a.shape[1], a.shape[1], dtype=torch.bool))
    return (L * (C @ B.transpose(1, 2))) @ x


# ---------------------------------------------------------------- 6. linear attention and the delta rule
def linear_attention_recurrent(q, k, v):
    """S_t = S_{t−1} + k_t v_tᵀ; o_t = S_tᵀ q_t. q, k: (Bt, T, dk), v: (Bt, T, dv). Constant-size state."""
    S = torch.zeros(q.shape[0], k.shape[-1], v.shape[-1], dtype=q.dtype)
    out = []
    for t in range(q.shape[1]):
        S = S + k[:, t, :, None] * v[:, t, None, :]
        out.append(torch.einsum("bk,bkv->bv", q[:, t], S))
    return torch.stack(out, 1)


def linear_attention_parallel(q, k, v):
    """The same thing in parallel form: (causal-masked Q Kᵀ) V, no softmax."""
    T = q.shape[1]
    return ((q @ k.transpose(1, 2)) * torch.tril(torch.ones(T, T))) @ v


def gated_delta_rule(q, k, v, beta, alpha=None, channel_alpha=None):
    """One function for the whole family (k should be L2-normalised):

        DeltaNet:          S_t = (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ           (alpha = None)
        Gated DeltaNet:    S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ        (scalar α_t per token)
        KDA (Kimi):        S_t = (I − β_t k_t k_tᵀ) Diag(α_t) S_{t−1} + β_t k_t v_tᵀ   (α_t per key channel)
        o_t = S_tᵀ q_t

    The delta rule *replaces* the value stored under key k (error-correcting, like the LMS/NLMS adaptive filter)
    instead of only adding to it as linear attention does; the gate lets the state forget.
    """
    Bt, T, dk = k.shape
    S = torch.zeros(Bt, dk, v.shape[-1], dtype=q.dtype)
    out = []
    for t in range(T):
        kt, vt, bt = k[:, t], v[:, t], beta[:, t, None]
        if channel_alpha is not None:
            S = channel_alpha[:, t, :, None] * S
        elif alpha is not None:
            S = alpha[:, t, None, None] * S
        v_old = torch.einsum("bk,bkv->bv", kt, S)                           # what the memory returns for k_t
        S = S + bt[..., None] * kt[:, :, None] * (vt - v_old)[:, None, :]
        out.append(torch.einsum("bk,bkv->bv", q[:, t], S))
    return torch.stack(out, 1)
