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
from plotly.subplots import make_subplots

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
