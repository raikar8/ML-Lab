"""Attention, one increment at a time.

    sdpa()                         Vaswani et al. 2017, arXiv 1706.03762, eq. (1): softmax(QKᵀ/√d_k + M) V
    MultiHeadAttention             same paper §3.2.2: h heads, concat, W_O
    GroupedQueryAttention(MHA)     Ainslie et al. 2023, arXiv 2305.13245: H_kv < H key/value heads shared by groups
    SlidingWindowAttention(GQA)    Beltagy et al. 2020 (Longformer) / Mistral 7B, arXiv 2310.06825: band mask
    MultiHeadLatentAttention       DeepSeek-V2, arXiv 2405.04434: low-rank joint KV compression + decoupled RoPE

Optional QK-norm (RMSNorm on q, k per head; Dehghani et al. 2023 ViT-22B, used by OLMo 2 and Qwen3) is a flag.
Shapes: x (B, T, d); q (B, H, T, D); k, v (B, H_kv, T, D).
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .cache import KVCache, LatentCache, RollingKVCache
from .norm import RMSNorm
from .pos import PositionalEncoding, apply_rope
from .registry import ATTENTION


def attention_mask(q_pos: torch.Tensor, k_pos: torch.Tensor, window: int | None = None) -> torch.Tensor:
    """Boolean (Tq, Tk): True where query i may attend to key j. Causal: k_pos ≤ q_pos; window: q_pos − k_pos < W."""
    allowed = k_pos[None, :] <= q_pos[:, None]
    if window is not None:
        allowed &= (q_pos[:, None] - k_pos[None, :]) < window
    return allowed


def sdpa(q, k, v, allowed: torch.Tensor | None = None, scale: float | None = None, return_weights: bool = False):
    """Scaled dot-product attention written out: the one function every interview asks for."""
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    scores = (q @ k.transpose(-2, -1)) * scale                       # (B, H, Tq, Tk)
    if allowed is not None:
        scores = scores.masked_fill(~allowed, float("-inf"))
    weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)      # softmax in fp32 for stability
    out = weights @ v                                                # (B, H, Tq, D)
    return (out, weights) if return_weights else out


class Attention(nn.Module):
    """Base class for every attention layer: same call signature, its own cache type."""

    def __init__(self, cfg, pos: PositionalEncoding):
        super().__init__()
        self.cfg, self.pos = cfg, pos
        self.last_weights = None        # filled when record_weights=True (for visualisation)
        self.record_weights = False

    def new_cache(self) -> KVCache:
        return KVCache()

    def forward(self, x, positions, cache=None):    # pragma: no cover - abstract
        raise NotImplementedError


@ATTENTION.register("mha")
class MultiHeadAttention(Attention):
    window: int | None = None

    def kv_heads(self) -> int:              # the ONE thing GQA changes
        return self.cfg.n_heads

    def __init__(self, cfg, pos):
        super().__init__(cfg, pos)
        d, h, dh = cfg.d_model, cfg.n_heads, cfg.head_dim
        self.n_heads, self.head_dim, self.n_kv = h, dh, self.kv_heads()
        self.wq = nn.Linear(d, h * dh, bias=False)
        self.wk = nn.Linear(d, self.n_kv * dh, bias=False)
        self.wv = nn.Linear(d, self.n_kv * dh, bias=False)
        self.wo = nn.Linear(h * dh, d, bias=False)
        self.q_norm = RMSNorm(dh) if cfg.qk_norm else None
        self.k_norm = RMSNorm(dh) if cfg.qk_norm else None

    def split(self, t, heads):              # (B, T, heads·D) → (B, heads, T, D)
        B, T, _ = t.shape
        return t.view(B, T, heads, self.head_dim).transpose(1, 2)

    def expand_kv(self, t):                 # share each K/V head across n_heads / n_kv query heads
        rep = self.n_heads // self.n_kv
        return t if rep == 1 else t.repeat_interleave(rep, dim=1)

    def forward(self, x, positions, cache=None):
        B, T, _ = x.shape
        q = self.split(self.wq(x), self.n_heads)
        k = self.split(self.wk(x), self.n_kv)
        v = self.split(self.wv(x), self.n_kv)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = self.pos.rotate(q, k, positions)
        k_pos = positions
        if cache is not None:
            k, v, k_pos = cache.update(k, v, positions)
        allowed = attention_mask(positions, k_pos, self.window)
        out = sdpa(q, self.expand_kv(k), self.expand_kv(v), allowed, return_weights=self.record_weights)
        if self.record_weights:
            out, self.last_weights = out
        return self.wo(out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim))


@ATTENTION.register("gqa")
class GroupedQueryAttention(MultiHeadAttention):
    """n_kv_heads=n_heads is MHA, n_kv_heads=1 is MQA (Shazeer 2019, arXiv 1911.02150). KV cache ∝ n_kv_heads."""

    def kv_heads(self) -> int:
        return self.cfg.kv_heads


@ATTENTION.register("swa")
class SlidingWindowAttention(GroupedQueryAttention):
    """Each token sees only the last `window` tokens (itself included). With window ≥ T it equals full attention."""

    def __init__(self, cfg, pos):
        super().__init__(cfg, pos)
        if cfg.window is None or cfg.window < 1:
            raise ValueError("sliding-window attention needs cfg.window >= 1")
        self.window = cfg.window

    def new_cache(self):
        return RollingKVCache(self.window)


@ATTENTION.register("mla")
class MultiHeadLatentAttention(Attention):
    """Multi-head Latent Attention (DeepSeek-V2 §2.1).

        c_KV = x W_DKV                       (d_c)        ← the only thing cached, plus k_R
        k_C  = c_KV W_UK,  v = c_KV W_UV     (H × D each)
        k_R  = RoPE(x W_KR)                  (d_R, shared by all heads)
        q    = [x W_Q ; RoPE(x W_QR)]        (H × (D + d_R))
        score = q·[k_C ; k_R] / √(D + d_R)

    Because RoPE would break the "absorb W_UK into W_Q" trick, the positional part is carried by the small
    decoupled key k_R. Cache per token per layer: d_c + d_R numbers instead of 2·H·D.
    (Query compression c_Q from the paper is omitted for clarity.)
    """

    def __init__(self, cfg, pos):
        super().__init__(cfg, pos)
        d, h, dh = cfg.d_model, cfg.n_heads, cfg.head_dim
        self.n_heads, self.head_dim, self.d_c, self.d_r = h, dh, cfg.d_latent, cfg.d_rope
        self.theta = cfg.rope_theta
        self.w_dkv = nn.Linear(d, self.d_c, bias=False)
        self.kv_norm = RMSNorm(self.d_c)
        self.w_uk = nn.Linear(self.d_c, h * dh, bias=False)
        self.w_uv = nn.Linear(self.d_c, h * dh, bias=False)
        self.w_kr = nn.Linear(d, self.d_r, bias=False)
        self.w_q = nn.Linear(d, h * dh, bias=False)
        self.w_qr = nn.Linear(d, h * self.d_r, bias=False)
        self.wo = nn.Linear(h * dh, d, bias=False)

    def new_cache(self):
        return LatentCache()

    def _heads(self, t, width):
        B, T, _ = t.shape
        return t.view(B, T, self.n_heads, width).transpose(1, 2)

    def compress(self, x, positions):
        c_kv = self.kv_norm(self.w_dkv(x))                                      # (B, T, d_c)
        k_r = apply_rope(self.w_kr(x), positions, self.theta)                   # (B, T, d_R)
        return c_kv, k_r

    def forward(self, x, positions, cache=None, absorbed: bool = False):
        B, T, _ = x.shape
        c_kv, k_r = self.compress(x, positions)
        k_pos = positions
        if cache is not None:
            c_kv, k_r, k_pos = cache.update(c_kv, k_r, positions)
        q_c = self._heads(self.w_q(x), self.head_dim)                            # (B, H, T, D)
        q_r = apply_rope(self._heads(self.w_qr(x), self.d_r), positions, self.theta)
        scale = 1.0 / math.sqrt(self.head_dim + self.d_r)
        allowed = attention_mask(positions, k_pos)
        if absorbed:
            # score_c = q_c · (W_UK c) = (W_UKᵀ q_c) · c : attend directly over the latent, never expanding K
            w_uk = self.w_uk.weight.view(self.n_heads, self.head_dim, self.d_c)  # per-head (D, d_c)
            q_lat = torch.einsum("bhtd,hdc->bhtc", q_c, w_uk)
            scores = torch.einsum("bhtc,bsc->bhts", q_lat, c_kv)
        else:
            k_c = self._heads(self.w_uk(c_kv), self.head_dim)
            scores = q_c @ k_c.transpose(-2, -1)
        scores = scores + torch.einsum("bhtr,bsr->bhts", q_r, k_r)              # shared RoPE key for all heads
        scores = (scores * scale).masked_fill(~allowed, float("-inf"))
        w = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        if self.record_weights:
            self.last_weights = w
        v = self._heads(self.w_uv(c_kv), self.head_dim)
        out = w @ v
        return self.wo(out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim))
