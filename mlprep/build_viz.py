"""Visualisations for the Build-an-LLM track: each one shows what an increment changes and what it buys.

All numbers are computed live from `tiny_tf` (small models on CPU) except where a chart cites a published model card.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn.functional as F
from plotly.subplots import make_subplots
from torch import nn

from tiny_tf import DecoderLM, LoopedLM, ModelConfig
from tiny_tf.analysis import active_param_count, human_bytes, kv_bytes_per_token, kv_cache_bytes, param_count
from tiny_tf.attention import attention_mask, sdpa
from tiny_tf.ffn import TopKMoE
from tiny_tf.model import exit_distribution, sample
from tiny_tf.pos import apply_rope

REF = ModelConfig(d_model=4096, n_heads=32, n_layers=32, max_seq_len=131072)   # a Llama-2-7B-sized reference
TEXT = ("the cat sat on the mat. the dog sat on the log. the cat saw the dog. " * 8).encode()


def _heat(z, title, x=None, y=None, colorscale="Blues", zmin=None, zmax=None):
    fig = go.Figure(go.Heatmap(z=z, x=x, y=y, colorscale=colorscale, zmin=zmin, zmax=zmax, showscale=False))
    fig.update_layout(title=title, height=300, margin=dict(l=10, r=10, t=40, b=10), yaxis_autorange="reversed")
    return fig


@st.cache_resource(show_spinner="Training a tiny model on a toy text (a few seconds)…")
def trained_tiny(steps: int = 120) -> DecoderLM:
    torch.manual_seed(0)
    m = DecoderLM(ModelConfig(n_layers=2, n_heads=4, d_model=64))
    data = torch.tensor(list(TEXT))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(steps):
        i = torch.randint(0, len(data) - 65, (16,))
        x = torch.stack([data[j:j + 64] for j in i]); y = torch.stack([data[j + 1:j + 65] for j in i])
        loss = m.loss(x, y); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def viz_attention():
    c1, c2 = st.columns(2)
    T = c1.slider("Sequence length", 4, 24, 10, key="v-att-T")
    pos = torch.arange(T)
    c1.plotly_chart(_heat(attention_mask(pos, pos).int().numpy(), "Causal mask: query (rows) may see key (cols)"),
                    width="stretch")
    torch.manual_seed(1)
    ds = [4, 16, 64, 256, 1024]
    ent_scaled, ent_raw = [], []
    for d in ds:
        q, k = torch.randn(1, 1, 64, d), torch.randn(1, 1, 64, d)
        for scale, acc in ((1 / math.sqrt(d), ent_scaled), (1.0, ent_raw)):
            w = torch.softmax(q @ k.transpose(-1, -2) * scale, -1)
            acc.append(float(-(w * (w + 1e-12).log()).sum(-1).mean()))
    fig = go.Figure([go.Scatter(x=ds, y=ent_scaled, name="with ÷√d (paper)", mode="lines+markers"),
                     go.Scatter(x=ds, y=ent_raw, name="without scaling", mode="lines+markers")])
    fig.update_layout(title="Why ÷√d: softmax entropy over 64 keys", xaxis_type="log", xaxis_title="head dim d",
                      yaxis_title="entropy (nats; max ln 64 = 4.16)", height=300, margin=dict(l=10, r=10, t=40, b=10))
    c2.plotly_chart(fig, width="stretch")
    st.caption("Without scaling, scores grow like √d, the softmax becomes nearly one-hot (entropy → 0) and its gradients "
               "vanish. With ÷√d the weights stay spread out at any head size.")


def viz_heads():
    m = trained_tiny()
    text = st.text_input("Text to inspect", "the cat sat on the mat.", key="v-heads-text")[:40] or "the cat"
    idx = torch.tensor([list(text.encode())])
    attn = m.blocks[-1].attn
    attn.record_weights = True
    with torch.no_grad():
        m(idx)
    attn.record_weights = False
    w = attn.last_weights[0].numpy()
    labels = [repr(ch)[1:-1] or "␠" for ch in text]
    fig = make_subplots(1, w.shape[0], subplot_titles=[f"head {h}" for h in range(w.shape[0])])
    for h in range(w.shape[0]):
        fig.add_trace(go.Heatmap(z=w[h], x=labels, y=labels, colorscale="Blues", showscale=False), 1, h + 1)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Last layer of a 2-layer model trained for a few seconds on a repetitive toy text. Different heads "
               "learn different patterns (previous character, start of word, repeated context): that is why there "
               "are several heads.")


def viz_rope():
    c1, c2 = st.columns(2)
    d = 32
    pos = torch.arange(64)
    inv = 10_000 ** (-torch.arange(0, d, 2) / d)
    ang = (pos[:, None] * inv[None, :]).cos().numpy()
    c1.plotly_chart(_heat(ang.T, "cos(m·θ_i): fast pairs (top) to slow pairs (bottom)", colorscale="RdBu",
                          zmin=-1, zmax=1), width="stretch")
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, d), torch.randn(1, 1, 1, d)
    delta = 5
    ms = list(range(delta, 60))
    rope = [float((apply_rope(q, torch.tensor([m_])) * apply_rope(k, torch.tensor([m_ - delta]))).sum()) for m_ in ms]
    pe = torch.zeros(64, d)
    div = torch.exp(torch.arange(0, d, 2) * (-math.log(10_000.0) / d))
    pe[:, 0::2] = torch.sin(pos[:, None] * div); pe[:, 1::2] = torch.cos(pos[:, None] * div)
    absolute = [float(((q[0, 0, 0] + pe[m_]) * (k[0, 0, 0] + pe[m_ - delta])).sum()) for m_ in ms]
    fig = go.Figure([go.Scatter(x=ms, y=rope, name="RoPE (rotate q, k)"),
                     go.Scatter(x=ms, y=absolute, name="absolute (add sinusoids)")])
    fig.update_layout(title=f"Score between query at m and key at m−{delta}, as m moves", xaxis_title="m",
                      height=300, margin=dict(l=10, r=10, t=40, b=10))
    c2.plotly_chart(fig, width="stretch")
    st.caption("RoPE's score depends only on the distance (flat line); with absolute encodings the same pair of tokens "
               "scores differently depending on where it appears.")


@st.cache_data(show_spinner=False)
def _grad_norms(prenorm: bool, layers: int = 24) -> list[float]:
    torch.manual_seed(0)
    m = DecoderLM(ModelConfig(n_layers=layers, norm="layernorm", ffn="gelu", pos="learned", prenorm=prenorm))
    idx = torch.randint(0, 256, (4, 33))
    m.loss(idx[:, :-1], idx[:, 1:]).backward()
    return [float(b.attn.wq.weight.grad.norm()) for b in m.blocks]


def viz_prenorm():
    post, pre = _grad_norms(False), _grad_norms(True)
    fig = go.Figure([go.Scatter(y=post, name="post-norm (2017)", mode="lines+markers"),
                     go.Scatter(y=pre, name="pre-norm (GPT-2 onward)", mode="lines+markers")])
    fig.update_layout(title="Gradient norm of each layer's W_Q at initialisation (24 layers)", yaxis_type="log",
                      xaxis_title="layer (0 = input side)", height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    rows = []
    for name, cfg in [("GELU MLP (4·d)", ModelConfig(ffn="gelu")), ("SwiGLU (≈8/3·d, 3 matrices)", ModelConfig())]:
        f = DecoderLM(cfg).blocks[0].ffn
        rows.append({"FFN": name, "hidden size": cfg.ffn_dim, "params": sum(p.numel() for p in f.parameters())})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Pre-norm keeps an identity path, so gradients reach every layer at similar scale. SwiGLU's 8/3·d hidden "
               "size keeps the parameter count close to the 4·d GELU MLP while adding a learned gate.")


def viz_training():
    c1, c2 = st.columns(2)
    if c1.button("Overfit one batch (≈3 s)", key="v-train-go"):
        torch.manual_seed(0)
        m = DecoderLM(ModelConfig(n_layers=2))
        idx = torch.tensor([list(TEXT[:65])])
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        losses = []
        for _ in range(150):
            loss = m.loss(idx[:, :-1], idx[:, 1:]); opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        fig = go.Figure(go.Scatter(y=losses))
        fig.add_hline(y=math.log(256), line_dash="dot", annotation_text="ln 256 (uniform guess)")
        fig.update_layout(title="Loss on one repeated batch", xaxis_title="step", height=300,
                          margin=dict(l=10, r=10, t=40, b=10))
        c1.plotly_chart(fig, width="stretch")
    temp = c2.slider("Temperature", 0.1, 2.0, 1.0, 0.1, key="v-train-t")
    top_k = c2.slider("top-k (0 = off)", 0, 10, 0, key="v-train-k")
    top_p = c2.slider("top-p", 0.1, 1.0, 1.0, 0.05, key="v-train-p")
    logits = torch.tensor([3.0, 2.5, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0])
    p = torch.softmax(logits / temp, -1)
    keep = torch.ones_like(p, dtype=torch.bool)
    if top_k:
        keep &= torch.zeros_like(keep).scatter(0, torch.topk(p, top_k).indices, True)
    order = torch.argsort(p, descending=True)
    cum = p[order].cumsum(0) - p[order]
    keep_p = torch.zeros_like(keep); keep_p[order[cum < top_p]] = True
    keep &= keep_p
    q = torch.where(keep, p, torch.zeros_like(p)); q = q / q.sum()
    fig = go.Figure([go.Bar(y=p.numpy(), name="after temperature"), go.Bar(y=q.numpy(), name="after top-k / top-p")])
    fig.update_layout(title="Next-token distribution over 10 candidates", height=300, barmode="group",
                      margin=dict(l=10, r=10, t=40, b=10))
    c2.plotly_chart(fig, width="stretch")


@st.cache_data(show_spinner="Timing decode with and without the cache…")
def _decode_times():
    torch.manual_seed(0)
    m = DecoderLM(ModelConfig(n_layers=4, d_model=128, n_heads=4, max_seq_len=512)).eval()
    rows = []
    for T in (16, 64, 128, 256, 384):
        idx = torch.randint(0, 256, (1, T))
        with torch.no_grad():
            t0 = time.perf_counter()
            for _ in range(3):
                m(idx)                                         # recompute everything for the next token
            full = (time.perf_counter() - t0) / 3
            cache = m.new_cache(); m(idx, cache)
            nxt = idx[:, -1:]
            t0 = time.perf_counter()
            for _ in range(3):
                m(nxt, cache)
            cached = (time.perf_counter() - t0) / 3
        rows.append({"context": T, "no cache (ms)": full * 1e3, "KV cache (ms)": cached * 1e3})
    return pd.DataFrame(rows)


def viz_kvcache():
    df = _decode_times()
    fig = go.Figure([go.Scatter(x=df.context, y=df["no cache (ms)"], name="recompute all K, V", mode="lines+markers"),
                     go.Scatter(x=df.context, y=df["KV cache (ms)"], name="with KV cache", mode="lines+markers")])
    fig.update_layout(title="Time to produce one more token (4-layer model on this CPU)", xaxis_title="tokens so far",
                      yaxis_title="ms", height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Cache memory for the 7B-sized reference model: {human_bytes(kv_bytes_per_token(REF))} per token, "
               f"{human_bytes(kv_cache_bytes(REF, 131072))} at 128K context, which is more than its weights in bf16.")


def _ladder():
    return [("MHA (32 KV heads)", REF), ("GQA (8 KV heads)", REF.with_(attention="gqa", n_kv_heads=8)),
            ("MQA (1 KV head)", REF.with_(attention="gqa", n_kv_heads=1)),
            ("MLA (d_c=512, d_R=64)", REF.with_(attention="mla", d_latent=512, d_rope=64)),
            ("SWA (GQA-8, 4K window)", REF.with_(attention="swa", n_kv_heads=8, window=4096))]


def viz_kvladder():
    c1, c2 = st.columns(2)
    lad = _ladder()[:4]
    per_tok = [kv_bytes_per_token(c) / 1024 for _, c in lad]
    fig = go.Figure(go.Bar(x=[n for n, _ in lad], y=per_tok, text=[f"{v:.0f} KiB" for v in per_tok],
                           textposition="outside"))
    fig.update_layout(title="KV cache per token (32 layers, bf16)", yaxis_title="KiB", height=330,
                      margin=dict(l=10, r=10, t=40, b=10))
    c1.plotly_chart(fig, width="stretch")
    ctx = np.array([1024, 4096, 16384, 32768, 65536, 131072])
    fig = go.Figure([go.Scatter(x=ctx, y=[kv_cache_bytes(c, int(t)) / 2**30 for t in ctx], name=n)
                     for n, c in _ladder()])
    fig.add_hline(y=13.5, line_dash="dot", annotation_text="the weights themselves (≈7B × 2 bytes)")
    fig.update_layout(title="Cache size vs context", xaxis_type="log", xaxis_title="context (tokens)",
                      yaxis_title="GiB per sequence", height=330, margin=dict(l=10, r=10, t=40, b=10))
    c2.plotly_chart(fig, width="stretch")
    st.caption("Published anchors (model cards / reports): Qwen3.5 caches about 30 KiB per token by mixing Gated "
               "DeltaNet layers with full attention; DeepSeek-V4-Pro at 1M context uses about 10% of V3.2's KV cache.")


def viz_window():
    c1, c2 = st.columns(2)
    W = c1.slider("Window W", 1, 12, 4, key="v-win-W")
    pos = torch.arange(16)
    c1.plotly_chart(_heat(attention_mask(pos, pos, W).int().numpy(), f"Sliding window W={W}"), width="stretch")
    ctx = np.array([1024, 4096, 16384, 65536, 131072])
    full, swa = REF.with_(attention="gqa", n_kv_heads=8), REF.with_(attention="swa", n_kv_heads=8, window=4096)
    fig = go.Figure([go.Scatter(x=ctx, y=[kv_cache_bytes(full, int(t)) / 2**30 for t in ctx], name="full attention"),
                     go.Scatter(x=ctx, y=[kv_cache_bytes(swa, int(t)) / 2**30 for t in ctx], name="sliding window 4K")])
    fig.update_layout(title="KV cache (GQA-8, 32 layers)", xaxis_type="log", yaxis_title="GiB", height=300,
                      margin=dict(l=10, r=10, t=40, b=10))
    c2.plotly_chart(fig, width="stretch")
    st.caption("Through L stacked window layers information can still travel about L·W tokens. Gemma 3 mixes 5 local "
               "layers (1,024 window) with 1 global layer, so 5/6 of its layers have a flat cache.")


@st.cache_data(show_spinner="Simulating router balancing…")
def _moe_balance(steps: int = 200):
    torch.manual_seed(0)
    cfg = ModelConfig(ffn="moe", n_experts=8, top_k=2, router="aux_free", d_ff=16)
    moe = TopKMoE(cfg)
    with torch.no_grad():
        moe.router.weight[:2] += 0.6                    # two experts start out favoured
    x = torch.randn(2048, cfg.d_model)
    moe(x)
    first = moe.last_load.numpy().copy()
    spread = []
    for _ in range(steps):
        moe(x); moe.update_bias(0.02)
        spread.append(float(moe.last_load.std() / moe.last_load.mean()))
    return first, moe.last_load.numpy().copy(), spread


def viz_moe():
    first, last, spread = _moe_balance()
    c1, c2 = st.columns(2)
    fig = go.Figure([go.Bar(y=first, name="step 0"), go.Bar(y=last, name="after 200 bias updates")])
    fig.update_layout(title="Tokens per expert (8 experts, top-2, aux-loss-free bias)", xaxis_title="expert",
                      height=300, barmode="group", margin=dict(l=10, r=10, t=40, b=10))
    c1.plotly_chart(fig, width="stretch")
    rows = []
    for n_exp in (1, 4, 8, 16):
        cfg = ModelConfig(ffn="moe", n_experts=n_exp, top_k=min(2, n_exp), d_ff=64) if n_exp > 1 else ModelConfig(d_ff=128)
        m = DecoderLM(cfg)
        rows.append({"experts": n_exp, "total": param_count(m), "active per token": active_param_count(m)})
    df = pd.DataFrame(rows)
    fig = go.Figure([go.Bar(x=df.experts.astype(str), y=df.total, name="total parameters"),
                     go.Bar(x=df.experts.astype(str), y=df["active per token"], name="active per token")])
    fig.update_layout(title="More experts: more parameters, same compute", xaxis_title="experts (top-2)",
                      height=300, barmode="group", margin=dict(l=10, r=10, t=40, b=10))
    c2.plotly_chart(fig, width="stretch")
    st.caption(f"Load imbalance (std/mean) fell from {spread[0]:.2f} to {spread[-1]:.2f} without any auxiliary loss: "
               "DeepSeek-V3's selection bias does the balancing, so the language-model gradient stays clean.")


def viz_mla():
    c1, c2 = st.columns(2)
    d_c = c1.select_slider("Latent size d_c", [128, 256, 512, 1024], 512, key="v-mla-dc")
    d_r = c1.select_slider("Decoupled RoPE dim d_R", [32, 64, 128], 64, key="v-mla-dr")
    heads = c1.select_slider("Heads h (head dim 128)", [8, 16, 32, 64, 128], 32, key="v-mla-h")
    vals = {"MHA: 2·h·128": 2 * heads * 128, "GQA-8: 2·8·128": 2 * 8 * 128, f"MLA: d_c + d_R": d_c + d_r}
    fig = go.Figure(go.Bar(x=list(vals), y=list(vals.values()), text=list(vals.values()), textposition="outside"))
    fig.update_layout(title="Numbers cached per token per layer", height=320, margin=dict(l=10, r=10, t=40, b=10))
    c2.plotly_chart(fig, width="stretch")
    c1.caption("DeepSeek-V2/V3 use d_c = 512 and d_R = 64 with 128 heads: 576 numbers per token per layer instead of "
               "32,768 for MHA.")


def viz_looped():
    c1, c2 = st.columns(2)
    loops = [1, 2, 4]
    fig = go.Figure([go.Bar(x=[str(n) for n in loops], y=[50.3, 59.5, 61.8], name="SWE-bench Verified"),
                     go.Bar(x=[str(n) for n in loops], y=[10.03, 10.08, 10.03], name="AA-Omniscience (knowledge)")])
    fig.update_layout(title="NVIDIA Dory1.0-4B: more loops, same weights", xaxis_title="loops at inference",
                      height=320, barmode="group", margin=dict(l=10, r=10, t=40, b=10))
    c1.plotly_chart(fig, width="stretch")
    c1.caption("Source: NVIDIA's Dory1.0-4B model card (Oct 2026). Loops add reasoning, not knowledge.")
    bias = c2.slider("Exit-gate bias (higher = exits earlier)", -3.0, 3.0, 0.0, 0.5, key="v-loop-b")
    n = c2.slider("Loops", 2, 8, 4, key="v-loop-n")
    lam = torch.sigmoid(torch.tensor(bias)).repeat(n)
    p = exit_distribution([l.reshape(1) for l in lam]).squeeze(-1).numpy()
    fig = go.Figure(go.Bar(x=[f"loop {i + 1}" for i in range(n)], y=p))
    fig.update_layout(title="Exit distribution p_i = λ_i ∏(1−λ_j)", height=300, margin=dict(l=10, r=10, t=40, b=10))
    c2.plotly_chart(fig, width="stretch")
    c2.caption(f"Expected loops: {(p * np.arange(1, n + 1)).sum():.2f} · parameters don't change with the loop count.")


def viz_scoreboard():
    rows = []
    for name, cfg in _ladder():
        rows.append({"variant": name, "KV / token": human_bytes(kv_bytes_per_token(cfg)),
                     "cache @ 32K": human_bytes(kv_cache_bytes(cfg, 32768)),
                     "cache @ 128K": human_bytes(kv_cache_bytes(cfg, 131072))})
    st.markdown("**Attention variants on the 7B-sized reference (32 layers, d = 4096, bf16)**")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    small = {"dense (MHA, SwiGLU)": ModelConfig(), "GQA-2": ModelConfig(attention="gqa", n_kv_heads=2),
             "MLA": ModelConfig(attention="mla"), "MoE 8×top-2": ModelConfig(ffn="moe", n_experts=8, top_k=2),
             "MoE + shared expert": ModelConfig(ffn="moe", n_experts=8, top_k=2, n_shared_experts=1)}
    rows = []
    for name, cfg in small.items():
        m = DecoderLM(cfg)
        rows.append({"tiny_tf model": name, "total params": param_count(m), "active params": active_param_count(m),
                     "KV numbers / token / layer": int(kv_bytes_per_token(cfg, 1) / cfg.n_layers)})
    lp = LoopedLM(ModelConfig(n_loops=4))
    rows.append({"tiny_tf model": "looped (1+1+1 layers, 4 loops)", "total params": param_count(lp),
                 "active params": param_count(lp), "KV numbers / token / layer": int(kv_bytes_per_token(lp.cfg, 1) / lp.cfg.n_layers)})
    st.markdown("**The models you built (d = 64, 2 layers)**")
    st.dataframe(pd.DataFrame(rows), hide_index=True)


VIZ = {"attention": viz_attention, "heads": viz_heads, "rope": viz_rope, "prenorm": viz_prenorm,
       "training": viz_training, "kvcache": viz_kvcache, "kvladder": viz_kvladder, "window": viz_window,
       "moe": viz_moe, "mla": viz_mla, "looped": viz_looped, "scoreboard": viz_scoreboard}


# ======================================================================= SSM → Mamba track
from tiny_tf import ssm as _ssm  # noqa: E402
from tiny_tf import inference as _inf  # noqa: E402


def _fig(title, height=300, **kw):
    fig = go.Figure()
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40, b=10), **kw)
    return fig


def viz_scan():
    c1, c2 = st.columns(2)
    T = np.array([16, 64, 256, 1024, 4096, 16384])
    fig = _fig("Steps to process a sequence", xaxis_type="log", yaxis_type="log", xaxis_title="sequence length T")
    fig.add_scatter(x=T, y=T, name="sequential loop: T steps")
    fig.add_scatter(x=T, y=np.ceil(np.log2(T)), name="parallel scan: ⌈log₂T⌉ rounds")
    c1.plotly_chart(fig, width="stretch")
    fig = _fig("What a 1-state recurrence remembers: weight on the input k steps back", xaxis_title="k")
    for a in (0.5, 0.9, 0.99):
        fig.add_scatter(x=list(range(60)), y=[a ** k for k in range(60)], name=f"a = {a}")
    c2.plotly_chart(fig, width="stretch")
    st.caption("Linear recurrences combine associatively, so T steps become log₂T parallel rounds. The decay a sets "
               "the memory length (about 1/(1−a) steps), the same exponential window as a one-pole IIR filter.")


def viz_discretize():
    dts = np.logspace(-3, 0, 60)
    fig = _fig("ZOH: Ā = exp(Δ·a) for a = −1 (stable pole)", xaxis_type="log", xaxis_title="step size Δ")
    fig.add_scatter(x=dts, y=np.exp(-dts), name="Ā (memory per step)")
    fig.add_scatter(x=dts, y=1 - np.exp(-dts), name="B̄ (weight of the new input)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Small Δ: Ā ≈ 1, the state barely changes (long memory). Large Δ: Ā → 0, the state is replaced by the "
               "current input. Mamba (S04) makes Δ depend on each token.")


def viz_s4d():
    torch.manual_seed(0)
    layer = _ssm.S4DLayer(4, 16)
    with torch.no_grad():
        K = layer.kernel(200).numpy()
    c1, c2 = st.columns(2)
    fig = _fig("Impulse responses K_k = C·Ā^k·B̄ (4 channels)", xaxis_title="lag k")
    for c in range(4):
        fig.add_scatter(y=K[c], name=f"channel {c}")
    c1.plotly_chart(fig, width="stretch")
    rows = []
    for T in (64, 256, 1024):
        u = torch.randn(1, T, 4)
        with torch.no_grad():
            t0 = time.perf_counter(); layer.forward_recurrent(u); tr = time.perf_counter() - t0
            t0 = time.perf_counter(); y = layer.forward_conv(u); tc = time.perf_counter() - t0
            err = (layer.forward_recurrent(u) - y).abs().max().item()
        rows.append({"T": T, "recurrent (ms)": tr * 1e3, "FFT conv (ms)": tc * 1e3, "max |difference|": err})
    c2.dataframe(pd.DataFrame(rows), hide_index=True)
    c2.caption("Same parameters, same outputs: convolution mode for parallel training, recurrent mode for streaming.")


def viz_selective():
    T = 80
    x = torch.zeros(1, T, 1)
    x[0, 10, 0], x[0, 40, 0] = 1.0, 1.0
    A = -torch.ones(1, 1)
    Bm, Cm, D = torch.ones(1, T, 1), torch.ones(1, T, 1), torch.zeros(1)
    fig = _fig("Selective Δ_t: the same SSM ignores or keeps a pulse", xaxis_title="t")
    for name, d in [("S4-like: constant Δ = 0.1", torch.full((1, T, 1), 0.1)),
                    ("selective: Δ large at t=10 and tiny elsewhere", torch.where(torch.arange(T)[None, :, None] == 10,
                                                                                    torch.tensor(3.0), torch.tensor(0.002)))]:
        fig.add_scatter(y=_ssm.selective_scan(x, d, A, Bm, Cm, D)[0, :, 0].numpy(), name=name)
    st.plotly_chart(fig, width="stretch")
    rows = []
    for T in (64, 256, 1024, 4096):
        attn = ModelConfig(n_layers=4)
        rows.append({"context": T, "KV cache (attention, d=64, 4 layers)": human_bytes(kv_cache_bytes(attn, T, 4)),
                     "Mamba state (same size)": human_bytes(4 * (2 * 64 * 8 + 2 * 64 * 3) * 4)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("With a large Δ at t=10 the state takes the pulse and holds it (tiny Δ afterwards means 'keep'); the "
               "pulse at t=40 is ignored because Δ is tiny there. A time-invariant SSM can't make that choice. Memory: "
               "the recurrent state doesn't grow with context.")


def viz_ssd():
    torch.manual_seed(0)
    T = 24
    a = torch.rand(1, T) * 0.3 + 0.7
    cum = torch.cumsum(torch.log(a), 1)
    L = torch.exp(cum[:, :, None] - cum[:, None, :]) * torch.tril(torch.ones(T, T))
    c1, c2 = st.columns(2)
    c1.plotly_chart(_heat(L[0].numpy(), "Mamba-2's decay mask L (an 'attention mask' with decay)"), width="stretch")
    pos = torch.arange(T)
    c2.plotly_chart(_heat(attention_mask(pos, pos).float().numpy(), "Softmax attention's causal mask"), width="stretch")
    x, B, C = torch.randn(1, T, 3), torch.randn(1, T, 4), torch.randn(1, T, 4)
    err = (_ssm.ssd_recurrent(x, a, B, C) - _ssm.ssd_quadratic(x, a, B, C)).abs().max().item()
    st.caption(f"Recurrent form vs quadratic 'attention' form: max difference {err:.1e}. Same layer, two algorithms.")


def viz_delta():
    torch.manual_seed(0)
    dk, n_pairs = 16, 40
    keys = torch.nn.functional.normalize(torch.randn(n_pairs, dk), dim=-1)
    vals = torch.randn(n_pairs, 1)
    # write each pair twice with a new value the second time; then query all keys
    order = list(range(n_pairs)) + list(range(n_pairs))
    new_vals = torch.randn(n_pairs, 1)
    V = torch.cat([vals, new_vals])[None]
    K = keys[order][None]
    Q = torch.cat([K, keys[None]], 1)
    Vq = torch.cat([V, torch.zeros(1, n_pairs, 1)], 1)
    lin = _ssm.linear_attention_recurrent(Q, torch.cat([K, torch.zeros(1, n_pairs, dk)], 1), Vq)[0, -n_pairs:, 0]
    dn = _ssm.gated_delta_rule(Q, torch.cat([K, torch.zeros(1, n_pairs, dk)], 1), Vq,
                               torch.cat([torch.ones(1, 2 * n_pairs), torch.zeros(1, n_pairs)], 1))[0, -n_pairs:, 0]
    target = new_vals[:, 0]
    fig = _fig("Recall after overwriting 40 key→value pairs (target = the newest values)", xaxis_title="key")
    fig.add_scatter(y=target.numpy(), name="newest value", mode="markers")
    fig.add_scatter(y=lin.numpy(), name="linear attention (adds)", mode="markers")
    fig.add_scatter(y=dn.numpy(), name="delta rule (replaces)", mode="markers")
    st.plotly_chart(fig, width="stretch")
    e_lin = float((lin - target).pow(2).mean()); e_dn = float((dn - target).pow(2).mean())
    st.caption(f"Mean squared recall error: linear attention {e_lin:.2f}, delta rule {e_dn:.2f}. The delta rule writes "
               "only the error between the new value and what the memory already returns: the LMS update.")


def viz_hybrid():
    ctx = np.array([1024, 8192, 32768, 131072])
    fig = _fig("Cache per sequence, 32 layers, GQA-8 attention layers (bf16)", xaxis_type="log",
               xaxis_title="context", yaxis_title="GiB")
    base = REF.with_(attention="gqa", n_kv_heads=8)
    per_layer = kv_bytes_per_token(base) / base.n_layers
    for name, n_attn in [("all attention (32)", 32), ("hybrid 3:1 (8 attention)", 8), ("1 in 8 attention (4)", 4)]:
        fig.add_scatter(x=ctx, y=[per_layer * n_attn * t / 2**30 for t in ctx], name=name)
    fig.add_scatter(x=ctx, y=[32 * 2 * 4096 * 16 * 2 / 2**30] * len(ctx), name="all recurrent (state only)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Hybrids keep a few attention layers for exact recall; the cache then grows at that fraction of the "
               "all-attention rate. The recurrent layers' state is constant.")


# ======================================================================= inference track
def viz_roofline():
    hw = _inf.H100_SXM
    n = st.select_slider("Decode batch size (sequences)", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512], 8, key="v-roof-n")
    I = np.logspace(-1, 4, 200)
    fig = _fig(f"Roofline: {hw.name}", xaxis_type="log", yaxis_type="log",
               xaxis_title="arithmetic intensity (FLOP / byte)", yaxis_title="attainable TFLOP/s", height=360)
    fig.add_scatter(x=I, y=np.minimum(hw.peak_flops, I * hw.bandwidth) / 1e12, name="roof", line=dict(color="gray"))
    for name, tokens in [("prefill, 2048-token prompt", 2048), (f"decode, batch {n}", n)]:
        i = _inf.matmul_intensity(tokens, 4096, 4096)
        fig.add_scatter(x=[i], y=[_inf.attainable(i, hw) / 1e12], name=name, mode="markers", marker=dict(size=14))
    fig.add_vline(x=hw.ridge, line_dash="dot", annotation_text=f"ridge ≈ {hw.ridge:.0f}")
    st.plotly_chart(fig, width="stretch")
    st.caption("For a 4096×4096 weight in bf16. Decode sits far left of the ridge: bandwidth-bound, so the GPU waits "
               "on memory. Larger batches move it right, which is why continuous batching raises throughput.")


def viz_paged():
    rng = np.random.default_rng(0)
    lengths = rng.integers(20, 400, size=24)
    max_len, block = 512, 16
    contiguous_used = lengths.sum() / (len(lengths) * max_len)
    paged_used = lengths.sum() / (np.ceil(lengths / block).sum() * block)
    fig = _fig("Share of reserved KV memory holding real tokens (24 requests)")
    fig.add_bar(x=["contiguous, reserve max length 512", "paged, 16-token blocks"],
                y=[100 * contiguous_used, 100 * paged_used], text=[f"{100 * contiguous_used:.0f}%", f"{100 * paged_used:.0f}%"],
                textposition="outside")
    fig.update_yaxes(range=[0, 110], title="% useful")
    st.plotly_chart(fig, width="stretch")
    model = DecoderLM(ModelConfig(attention="gqa", n_kv_heads=2)).eval()
    pool = _inf.BlockAllocator(256, 4, 2, model.cfg.head_dim)
    sys_prompt = torch.randint(0, 256, (1, 32))
    base = [_inf.PagedKVCache(pool) for _ in model.blocks]
    with torch.no_grad():
        model(sys_prompt, base)
    rows = [{"after": "system prompt (32 tokens)", "blocks in use": pool.used()}]
    users = [[c.fork() for c in base] for _ in range(8)]
    rows.append({"after": "8 users fork it (shared)", "blocks in use": pool.used()})
    with torch.no_grad():
        for u in users:
            model(torch.randint(0, 256, (1, 8)), u)
    rows.append({"after": "each user adds 8 tokens", "blocks in use": pool.used()})
    rows.append({"after": "without sharing (8 × 40 tokens)", "blocks in use": int(8 * np.ceil(40 / 4) * len(model.blocks))})
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def viz_batching():
    reqs = [_inf.Request(i, i // 2, 64, 8 + (i * 37) % 120) for i in range(40)]
    rows = []
    for name, cont in [("static", False), ("continuous", True)]:
        for mb in (4, 8, 16):
            r = _inf.simulate_batching(reqs, mb, continuous=cont)
            rows.append({"batching": name, "max batch": mb, "throughput (tok/step)": r["throughput"],
                         "mean latency (steps)": r["mean_latency"], "mean TTFT (steps)": r["mean_ttft"]})
    df = pd.DataFrame(rows)
    fig = _fig("Throughput vs max batch", xaxis_title="max batch", yaxis_title="tokens per step")
    for name in ("static", "continuous"):
        d = df[df.batching == name]
        fig.add_scatter(x=d["max batch"], y=d["throughput (tok/step)"], name=name, mode="lines+markers")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df.round(1), hide_index=True)


def viz_kvquant():
    torch.manual_seed(0)
    k, v, q = torch.randn(1, 4, 256, 64), torch.randn(1, 4, 256, 64), torch.randn(1, 4, 1, 64)
    ref = sdpa(q, k, v)
    rows = []
    for bits in (8, 6, 4, 3):
        qk, sk = _inf.quantize_kv(k, bits); qv, sv = _inf.quantize_kv(v, bits)
        out = sdpa(q, _inf.dequantize_kv(qk, sk), _inf.dequantize_kv(qv, sv))
        rows.append({"bits": bits, "bytes / value": bits / 8 + 4 / 64, "attention output error": float((out - ref).abs().max())})
    df = pd.DataFrame(rows)
    fig = _fig("KV bits vs attention-output error (per-token symmetric)", xaxis_title="bits", yaxis_title="max |error|")
    fig.add_bar(x=df.bits.astype(str), y=df["attention output error"])
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df, hide_index=True)
    st.caption("Bytes per value include one fp32 scale per 64 values. Keys have outlier channels in real models, which "
               "is why KIVI quantises keys per channel and values per token.")


def viz_speculative():
    alphas = np.linspace(0.3, 0.95, 14)
    fig = _fig("Expected tokens per target forward pass", xaxis_title="acceptance rate α")
    for g in (1, 2, 4, 8):
        fig.add_scatter(x=alphas, y=[_inf.expected_tokens_per_round(a, g) for a in alphas], name=f"γ = {g} drafts")
    st.plotly_chart(fig, width="stretch")
    g = torch.Generator().manual_seed(0)
    p_t = torch.softmax(torch.tensor([2.0, 1.0, 0.2, -1.0, 0.5]), 0)
    q_d = torch.softmax(torch.tensor([1.0, 2.0, 0.0, 0.0, 0.0]), 0)
    counts = torch.zeros(5)
    for _ in range(5000):
        x = torch.multinomial(q_d, 1, generator=g)
        counts[_inf.speculative_step(p_t[None], q_d[None], x, p_t, g)[0]] += 1
    fig = _fig("Token frequencies after rejection sampling (5,000 rounds)")
    fig.add_bar(y=q_d.numpy(), name="draft q"); fig.add_bar(y=p_t.numpy(), name="target p")
    fig.add_bar(y=(counts / counts.sum()).numpy(), name="accepted output")
    st.plotly_chart(fig, width="stretch")
    st.caption("The output matches the target, not the draft: the speed-up is lossless. Its size depends on how often "
               "the draft agrees with the target.")


def viz_flash():
    ctx = np.array([1024, 2048, 4096, 8192, 16384, 32768])
    fig = _fig("Estimated HBM traffic for one attention head (d = 128, bf16)", xaxis_type="log", yaxis_type="log",
               xaxis_title="context", yaxis_title="bytes")
    fig.add_scatter(x=ctx, y=[_inf.attention_hbm_bytes(int(t), 128, 64)["naive"] for t in ctx], name="naive")
    for blk in (64, 128, 256):
        fig.add_scatter(x=ctx, y=[_inf.attention_hbm_bytes(int(t), 128, blk)["tiled"] for t in ctx], name=f"tiled, block {blk}")
    st.plotly_chart(fig, width="stretch")
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 64, 16) for _ in range(3))
    p = torch.arange(64)
    err = (_inf.flash_attention(q, k, v, 16) - sdpa(q, k, v, attention_mask(p, p))).abs().max().item()
    st.caption(f"Tiled online softmax vs standard attention: max difference {err:.1e}. Exact, never storing the "
               "T×T matrix; bigger tiles (more on-chip SRAM) mean fewer passes over K and V.")


VIZ.update({"scan": viz_scan, "discretize": viz_discretize, "s4d": viz_s4d, "selective": viz_selective, "ssd": viz_ssd,
            "delta": viz_delta, "hybrid": viz_hybrid, "roofline": viz_roofline, "paged": viz_paged,
            "batching": viz_batching, "kvquant": viz_kvquant, "speculative": viz_speculative, "flash": viz_flash})


# ======================================================================= compression track
from tiny_tf import compress as _cq  # noqa: E402


def viz_formats():
    xs = torch.logspace(-4, 3, 400)
    fig = _fig("Relative rounding error across the number line", xaxis_type="log", yaxis_type="log",
               xaxis_title="|x|", yaxis_title="|cast(x) − x| / |x|", height=360)
    for f in ("fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1"):
        e = _cq.relative_spacing(f, xs).numpy()
        fig.add_scatter(x=xs.numpy(), y=np.maximum(e, 1e-8), name=f, mode="lines")
    s = 1.0 / 127
    fig.add_scatter(x=xs.numpy(), y=np.maximum(np.abs(np.clip(np.round(xs.numpy() / s), -127, 127) * s - xs.numpy())
                                               / xs.numpy(), 1e-8), name="int8, scale 1/127", mode="lines")
    st.plotly_chart(fig, width="stretch")
    st.caption("Floats keep roughly constant relative error over a wide range until they overflow (FP16 above 65504, "
               "E4M3 above 448). INT8 is precise only near its full range and useless for values far smaller than its "
               "step. That is why scales and block formats matter.")


def viz_quantize():
    c1, c2 = st.columns(2)
    bits = c1.select_slider("Bits", [2, 3, 4, 6, 8], 4, key="v-q-bits")
    torch.manual_seed(0)
    x = torch.randn(4000)
    x[:4] = torch.tensor([9.0, -8.0, 7.5, 10.0])                 # a few outliers
    fig = _fig(f"{bits}-bit grid over the data (min–max vs MSE-calibrated clipping)", height=300)
    fig.add_histogram(x=x.numpy(), nbinsx=120, name="values", opacity=0.5)
    for name, clip in (("min–max", None), ("MSE clip", _cq.mse_clip(x, bits))):
        s, _ = _cq.quant_params(x, bits, True, clip=clip)
        lv = (torch.arange(*_cq.qrange(bits, True)).float() * s).numpy()
        fig.add_scatter(x=lv, y=[0] * len(lv), mode="markers", name=f"{name} levels", marker=dict(size=7))
    c1.plotly_chart(fig, width="stretch")
    torch.manual_seed(1)
    w = torch.randn(64, 256) * torch.logspace(-2, 1, 64)[:, None]
    rows = []
    for b in (8, 6, 4, 3):
        rows.append({"bits": b, "per tensor": float((_cq.fake_quant(w, b) - w).pow(2).mean()),
                     "per channel": float((_cq.fake_quant(w, b, dim=0) - w).pow(2).mean()),
                     "per group (64)": float((_cq.group_fake_quant(w, b, 64) - w).pow(2).mean())})
    df = pd.DataFrame(rows)
    fig = _fig("Weight MSE by granularity (rows with very different ranges)", yaxis_type="log", xaxis_title="bits", height=300)
    for col in ("per tensor", "per channel", "per group (64)"):
        fig.add_scatter(x=df.bits, y=df[col], name=col, mode="lines+markers")
    c2.plotly_chart(fig, width="stretch")


def viz_int8():
    torch.manual_seed(0)
    X, w = torch.randn(128, 64), torch.randn(32, 64) * 0.1
    xs, _ = _cq.quant_params(X, 8); ws, _ = _cq.quant_params(w, 8)
    out = X @ w.T
    os_, _ = _cq.quant_params(out, 8)
    y = _cq.int8_linear(_cq.quantize(X, xs, 0), _cq.quantize(w, ws, 0), xs, ws, os_)
    err = ((y * os_ - out) / os_).flatten().numpy()
    m0, shift = _cq.quantize_multiplier(float(xs * ws / os_))
    fig = _fig("Integer-only layer: output error in units of the output step", xaxis_title="error (LSB)")
    fig.add_histogram(x=err, nbinsx=40)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Real multiplier s_x·s_w/s_y = {float(xs * ws / os_):.6f} is stored as M₀ = {m0} with a right shift of "
               f"{shift}: integer multiply, rounding shift, saturate. Most outputs are within ±1 step of the float result.")


@st.cache_data(show_spinner="Training with and without fake quantisation…")
def _qat_curves():
    torch.manual_seed(0)
    X = torch.randn(512, 16); y = torch.sin(X @ torch.randn(16, 1))
    out = {}
    for name in ("float, then 3-bit PTQ", "3-bit QAT"):
        torch.manual_seed(1)
        if name.startswith("float"):
            net = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1))
        else:
            net = nn.Sequential(_cq.QATLinear(16, 32, w_bits=3), nn.ReLU(), _cq.QATLinear(32, 1, w_bits=3))
        opt = torch.optim.Adam(net.parameters(), 1e-2)
        for _ in range(400):
            loss = F.mse_loss(net(X), y); opt.zero_grad(); loss.backward(); opt.step()
        if name.startswith("float"):
            with torch.no_grad():
                for layer in (net[0], net[2]):
                    layer.weight.copy_(_cq.fake_quant(layer.weight, 3, dim=0))
        with torch.no_grad():
            out[name] = float(F.mse_loss(net(X), y))
    return out


def viz_qat():
    res = _qat_curves()
    fig = _fig("Final loss with 3-bit weights")
    fig.add_bar(x=list(res), y=list(res.values()), text=[f"{v:.3f}" for v in res.values()], textposition="outside")
    st.plotly_chart(fig, width="stretch")
    st.caption("Training through the quantiser (with the straight-through estimator) lets the weights settle where the "
               "3-bit grid can represent them; rounding a float-trained model afterwards loses more.")


def viz_llmptq():
    torch.manual_seed(0)
    X = torch.randn(256, 64); X[:, [3, 17]] *= 40
    w = torch.randn(32, 64)
    xs, ws, s = _cq.smoothquant(X, w, 0.5)
    H = _cq.hadamard(64)
    c1, c2 = st.columns(2)
    fig = _fig("Per-channel max |activation|", xaxis_title="input channel", height=300)
    fig.add_scatter(y=X.abs().amax(0).numpy(), name="original (outlier channels)")
    fig.add_scatter(y=xs.abs().amax(0).numpy(), name="after SmoothQuant (α=0.5)")
    fig.add_scatter(y=(X @ H).abs().amax(0).numpy(), name="after Hadamard rotation")
    c1.plotly_chart(fig, width="stretch")
    Xc = torch.randn(256, 64) @ torch.randn(64, 64) * 0.3
    ref = Xc @ w.T
    rows = []
    for b in (8, 4, 3):
        rows.append({"bits": b, "round-to-nearest": float((Xc @ _cq.fake_quant(w, b, dim=0).T - ref).pow(2).mean()),
                     "GPTQ": float((Xc @ _cq.gptq(w, Xc, b).T - ref).pow(2).mean())})
    df = pd.DataFrame(rows)
    fig = _fig("Layer output error: GPTQ vs rounding", yaxis_type="log", xaxis_title="weight bits", height=300)
    fig.add_bar(x=df.bits.astype(str), y=df["round-to-nearest"], name="round-to-nearest")
    fig.add_bar(x=df.bits.astype(str), y=df["GPTQ"], name="GPTQ")
    c2.plotly_chart(fig, width="stretch")


def viz_blockfp():
    torch.manual_seed(0)
    w = torch.randn(64, 256) * (1 + 3 * torch.rand(64, 1))
    rows = [{"format": "INT4 per-group(32)", "bits/value": 4 + 16 / 32, "MSE": float((_cq.group_fake_quant(w, 4, 32) - w).pow(2).mean())},
            {"format": "MXFP4 (32, E8M0)", "bits/value": 4 + 8 / 32, "MSE": float((_cq.mx_quantize(w) - w).pow(2).mean())},
            {"format": "NVFP4 (16, E4M3 + fp32)", "bits/value": 4 + 8 / 16, "MSE": float((_cq.nvfp4_quantize(w) - w).pow(2).mean())},
            {"format": "FP8 E4M3 (no scale)", "bits/value": 8.0, "MSE": float((_cq.cast(w, "fp8_e4m3") - w).pow(2).mean())}]
    df = pd.DataFrame(rows)
    fig = _fig("Error vs storage cost on the same weights", xaxis_title="bits per value", yaxis_type="log")
    fig.add_scatter(x=df["bits/value"], y=df.MSE, text=df.format, mode="markers+text", textposition="top center",
                    marker=dict(size=12))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df, hide_index=True)


def viz_pruning():
    torch.manual_seed(0)
    X = torch.randn(512, 128); X[:, :4] *= 20
    w = torch.randn(64, 128)
    ref = X @ w.T
    sp = [0.1, 0.3, 0.5, 0.7, 0.9]
    fig = _fig("Layer output error vs sparsity (no retraining)", xaxis_title="sparsity", yaxis_type="log")
    fig.add_scatter(x=sp, y=[float((X @ (w * _cq.magnitude_mask(w, s)).T - ref).pow(2).mean()) for s in sp], name="magnitude")
    fig.add_scatter(x=sp, y=[float((X @ (w * _cq.wanda_mask(w, X, s)).T - ref).pow(2).mean()) for s in sp], name="Wanda")
    fig.add_scatter(x=[0.5], y=[float((X @ (w * _cq.two_four_mask(w)).T - ref).pow(2).mean())], name="2:4 (magnitude)",
                    mode="markers", marker=dict(size=12))
    st.plotly_chart(fig, width="stretch")
    m = _cq.two_four_mask(torch.randn(8, 16))
    st.plotly_chart(_heat(m.int().numpy(), "A 2:4 mask: two survivors in every group of four"), width="stretch")


def viz_distill():
    z = torch.tensor([4.0, 2.5, 1.0, 0.2, -1.0])
    fig = _fig("Teacher probabilities at different temperatures")
    for T in (1, 2, 4, 8):
        fig.add_bar(y=torch.softmax(z / T, 0).numpy(), name=f"T = {T}")
    fig.update_layout(barmode="group")
    st.plotly_chart(fig, width="stretch")
    st.caption("At T = 1 the teacher is nearly one-hot; higher T reveals how it ranks the wrong classes, the 'dark "
               "knowledge' the student learns from.")


def viz_lowrank():
    torch.manual_seed(0)
    rand = torch.randn(128, 128)
    lowr = torch.randn(128, 8) @ torch.randn(8, 128) + 0.1 * torch.randn(128, 128)
    fig = _fig("Singular values", yaxis_type="log", xaxis_title="index")
    fig.add_scatter(y=torch.linalg.svdvals(rand).numpy(), name="random matrix")
    fig.add_scatter(y=torch.linalg.svdvals(lowr).numpy(), name="rank-8 + noise (like a fine-tuning update)")
    st.plotly_chart(fig, width="stretch")
    st.caption("A low-rank-plus-noise matrix has a sharp knee, so a rank-8 factorisation keeps almost all of it. Random "
               "(and most pretrained) weights decay slowly, so truncating them loses information.")


def viz_lora():
    d = st.select_slider("Layer size (d × d)", [1024, 2048, 4096, 8192], 4096, key="v-lora-d")
    ranks = [1, 4, 8, 16, 64, 256]
    full = d * d
    fig = _fig(f"Trainable parameters for one {d}×{d} projection", xaxis_type="log", yaxis_type="log",
               xaxis_title="LoRA rank r")
    fig.add_scatter(x=ranks, y=[r * 2 * d for r in ranks], name="LoRA r·(in+out)", mode="lines+markers")
    fig.add_scatter(x=ranks, y=[full] * len(ranks), name="full fine-tuning", line=dict(dash="dot"))
    st.plotly_chart(fig, width="stretch")
    torch.manual_seed(0)
    target = torch.randn(64, 4) @ torch.randn(4, 64) * 0.1                 # a rank-4 "ideal" update
    base = nn.Linear(64, 64)
    X = torch.randn(512, 64)
    Y = base(X).detach() + X @ target.T
    rows = []
    for r in (1, 2, 4, 8):
        torch.manual_seed(1)
        lora = _cq.LoRALinear(nn.Linear(64, 64), r=r, alpha=r)
        lora.base.load_state_dict(base.state_dict())
        opt = torch.optim.Adam([lora.A, lora.B], 1e-2)
        for _ in range(300):
            loss = F.mse_loss(lora(X), Y); opt.zero_grad(); loss.backward(); opt.step()
        rows.append({"rank": r, "trainable": r * 128, "final MSE": float(loss)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("When the needed update has rank 4, LoRA with r ≥ 4 fits it almost exactly; smaller ranks can't.")


def viz_qlora():
    c1, c2 = st.columns(2)
    xs = np.linspace(-1.1, 1.1, 300)
    fig = _fig("NF4 levels sit at normal quantiles; INT4 levels are uniform", height=300)
    fig.add_scatter(x=xs, y=np.exp(-xs ** 2 / (2 * 0.35 ** 2)), name="weight density (≈ normal)", line=dict(color="gray"))
    fig.add_scatter(x=_cq.NF4.numpy(), y=[0.05] * 16, mode="markers", name="NF4", marker=dict(size=9))
    fig.add_scatter(x=np.arange(-7, 8) / 7, y=[-0.05] * 15, mode="markers", name="INT4 (symmetric)", marker=dict(size=9))
    c1.plotly_chart(fig, width="stretch")
    torch.manual_seed(0)
    w = torch.randn(256 * 64) * 0.02
    codes, am = _cq.nf4_quantize(w, 64)
    nf4 = float((_cq.nf4_dequantize(codes, am, w.shape) - w).pow(2).mean())
    int4 = float((_cq.group_fake_quant(w.reshape(1, -1), 4, 64).reshape(-1) - w).pow(2).mean())
    q, s, mean, n = _cq.double_quantize(am)
    rows = [{"scheme": "INT4 absmax, block 64", "MSE": int4, "scale bits / weight": 32 / 64},
            {"scheme": "NF4, block 64", "MSE": nf4, "scale bits / weight": 32 / 64},
            {"scheme": "NF4 + double quant", "MSE": nf4, "scale bits / weight": 8 / 64 + 32 / (64 * 256)}]
    c2.dataframe(pd.DataFrame(rows), hide_index=True)
    c2.caption("Same 4 bits per weight: NF4 matches the bell-shaped weights better than a uniform grid, and double "
               "quantisation cuts the scale overhead from 0.5 to about 0.127 bits per weight.")


@st.cache_data(show_spinner="Compressing a trained tiny model several ways…")
def _scoreboard():
    torch.manual_seed(0)
    m = trained_tiny()
    data = torch.tensor(list(TEXT))
    x = torch.stack([data[i:i + 64] for i in range(0, 400, 40)]); y = torch.stack([data[i + 1:i + 65] for i in range(0, 400, 40)])
    import copy
    rows = []

    def evaluate(model, name, bits_per_weight):
        with torch.no_grad():
            loss = float(F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1)))
        rows.append({"method": name, "≈ bits / weight": bits_per_weight, "val loss": loss})

    evaluate(m, "fp32 (trained)", 32)
    for name, bits, fn in [("int8 per-channel", 8, lambda w: _cq.fake_quant(w, 8, dim=0)),
                           ("int4 per-group(32)", 4.5, lambda w: _cq.group_fake_quant(w, 4, 32)),
                           ("NF4 block 64", 4.5, lambda w: _cq.nf4_dequantize(*_cq.nf4_quantize(w, 64), w.shape)),
                           ("3-bit per-channel", 3, lambda w: _cq.fake_quant(w, 3, dim=0)),
                           ("2:4 sparse (fp32)", 16, lambda w: w * _cq.two_four_mask(w)),
                           ("70% magnitude pruning", 9.6, lambda w: w * _cq.magnitude_mask(w, 0.7))]:
        mm = copy.deepcopy(m)
        with torch.no_grad():
            for mod in mm.modules():
                if isinstance(mod, nn.Linear) and mod.weight.shape[1] % 64 == 0 and mod.weight is not mm.embed.weight:
                    mod.weight.copy_(fn(mod.weight))
        evaluate(mm, name, bits)
    return pd.DataFrame(rows)


def viz_compression_scoreboard():
    df = _scoreboard()
    fig = _fig("Size vs quality on one trained tiny model (no fine-tuning after compression)",
               xaxis_title="≈ bits per weight", yaxis_title="validation loss")
    fig.add_scatter(x=df["≈ bits / weight"], y=df["val loss"], text=df.method, mode="markers+text",
                    textposition="top center", marker=dict(size=11))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df.round(3), hide_index=True)
    st.caption("Linear layers only (embeddings stay in fp32). Real deployments fine-tune after pruning or use QAT, which "
               "recovers most of the loss of the aggressive settings.")


VIZ.update({"formats": viz_formats, "quantize": viz_quantize, "int8": viz_int8, "qat": viz_qat, "llmptq": viz_llmptq,
            "blockfp": viz_blockfp, "pruning": viz_pruning, "distill": viz_distill, "lowrank": viz_lowrank,
            "lora": viz_lora, "qlora": viz_qlora, "compression_scoreboard": viz_compression_scoreboard})

from .train_viz import TRAIN_VIZ  # noqa: E402  (the "Train a small LLM" track)

VIZ.update(TRAIN_VIZ)
