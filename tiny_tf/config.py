"""One frozen dataclass describes every architecture in the track."""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 256          # byte-level by default: no tokenizer download needed
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    max_seq_len: int = 256
    # --- building blocks, chosen by registry name -------------------------------------------------
    attention: str = "mha"         # "mha" | "gqa" | "swa" | "mla"
    ffn: str = "swiglu"            # "gelu" | "swiglu" | "moe"
    norm: str = "rmsnorm"          # "layernorm" | "rmsnorm"
    pos: str = "rope"              # "none" | "sinusoidal" | "learned" | "rope"
    prenorm: bool = True           # False = the 2017 post-norm block
    # --- attention variants -------------------------------------------------------------------------
    n_kv_heads: int | None = None  # GQA: None means = n_heads (MHA); 1 means MQA
    qk_norm: bool = False          # RMSNorm on q and k per head (OLMo 2, Qwen3)
    window: int | None = None      # sliding-window size (Mistral, Gemma); None = full causal attention
    rope_theta: float = 10_000.0
    d_latent: int = 32             # MLA: compressed KV dimension d_c
    d_rope: int = 8                # MLA: decoupled RoPE key dimension per head
    # --- feed-forward variants ---------------------------------------------------------------------
    d_ff: int | None = None        # None → 4·d for GELU, ≈ 8/3·d (rounded to 8) for SwiGLU
    n_experts: int = 4             # MoE
    top_k: int = 2
    n_shared_experts: int = 0      # DeepSeekMoE shared experts
    router: str = "softmax_aux"    # "softmax_aux" (Switch/GShard-style aux loss) | "aux_free" (DeepSeek-V3 bias)
    # --- state-space / hybrid --------------------------------------------------------------------
    d_state: int = 8               # Mamba state size N per channel
    d_conv: int = 4                # Mamba causal depthwise convolution width
    ssm_expand: int = 2            # Mamba inner width = ssm_expand · d_model
    layer_pattern: str | None = None   # hybrids: e.g. "MMMA" = 3 Mamba layers then 1 attention layer (repeated)
    # --- model-level ------------------------------------------------------------------------------
    tie_embeddings: bool = True
    # --- looped / recurrent-depth model (LoopedLM) ----------------------------------------------
    n_prelude: int = 1
    n_core: int = 1
    n_coda: int = 1
    n_loops: int = 2
    inject_input: bool = True

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        kv = self.kv_heads
        if self.n_heads % kv:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.ffn == "moe" and not 1 <= self.top_k <= self.n_experts:
            raise ValueError("need 1 <= top_k <= n_experts")
        if self.pos == "rope" and self.head_dim % 2:
            raise ValueError("RoPE needs an even head dimension")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_heads(self) -> int:
        return self.n_heads if self.n_kv_heads is None else self.n_kv_heads

    @property
    def ffn_dim(self) -> int:
        if self.d_ff is not None:
            return self.d_ff
        if self.ffn == "gelu":
            return 4 * self.d_model
        return 8 * ((8 * self.d_model // 3 + 7) // 8)   # SwiGLU: keep params ≈ a 4·d GELU MLP

    def with_(self, **changes) -> "ModelConfig":
        return replace(self, **changes)
