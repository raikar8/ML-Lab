"""Numbers behind the visualisations: parameters, KV-cache bytes and FLOPs per token for any ModelConfig."""
from __future__ import annotations

import math

from .config import ModelConfig


def kv_bytes_per_token(cfg: ModelConfig, bytes_per_value: float = 2.0) -> float:
    """Cached bytes per token for the whole model (all layers), excluding sliding-window capping."""
    if cfg.attention == "mla":
        per_layer = cfg.d_latent + cfg.d_rope
    else:
        per_layer = 2 * cfg.kv_heads * cfg.head_dim
    return per_layer * cfg.n_layers * bytes_per_value


def kv_cache_bytes(cfg: ModelConfig, context: int, bytes_per_value: float = 2.0) -> float:
    """Total cache at a given context length; sliding-window layers keep at most `window` tokens."""
    tokens = min(context, cfg.window) if cfg.attention == "swa" and cfg.window else context
    return kv_bytes_per_token(cfg, bytes_per_value) * tokens


def param_count(model) -> int:
    seen, total = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def active_param_count(model) -> int:
    """Parameters used per token: an MoE layer counts only top_k routed experts plus shared experts."""
    from .ffn import TopKMoE
    total = param_count(model)
    for m in model.modules():
        if isinstance(m, TopKMoE):
            per_expert = sum(p.numel() for p in m.experts[0].parameters())
            total -= per_expert * (m.n_experts - m.top_k)
    return total


def attention_flops_per_token(cfg: ModelConfig, context: int) -> float:
    """≈ 4·d·T per layer for QKᵀ and AV at context T (sliding window caps T at the window)."""
    t = min(context, cfg.window) if cfg.attention == "swa" and cfg.window else context
    return 4 * cfg.d_model * t * cfg.n_layers


def human_bytes(n: float) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    i = 0 if n <= 0 else min(len(units) - 1, int(math.log(n, 1024)))
    return f"{n / 1024 ** i:.1f} {units[i]}"
