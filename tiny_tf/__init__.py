"""tiny_tf — a small, readable transformer built one increment at a time.

The reference implementation behind the "Build an LLM" track. Every class is one increment on top of an
earlier one, and every increment cites the paper it comes from. Design rule: **composition at the block level,
inheritance within a family** (MHA → GQA → sliding-window; FFN → SwiGLU → MoE), and a frozen `ModelConfig` plus
registries that build any variant by name.

    from tiny_tf import ModelConfig, DecoderLM
    model = DecoderLM(ModelConfig(attention="gqa", n_kv_heads=2, ffn="moe"))
"""
from .config import ModelConfig
from .model import DecoderLM, LoopedLM

__all__ = ["ModelConfig", "DecoderLM", "LoopedLM"]
