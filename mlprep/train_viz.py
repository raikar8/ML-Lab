"""Charts for the "Train a small LLM" track. Curves are real CPU training runs saved by tools/make_train_runs.py
(content/build/train_runs.json), so the page opens instantly; small interactive parts are computed live."""
from __future__ import annotations

import json
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import torch
from torch import nn

from tiny_tf import DecoderLM, ModelConfig
from tiny_tf.analysis import kv_bytes_per_token
from tiny_tf.train import ByteTokenizer, chinchilla_optimal, init_gpt2, lr_at

from .content import ROOT

RUNS = ROOT / "content" / "build" / "train_runs.json"
LN_V = math.log(256)
LABEL = {
    "init_gpt2": "GPT-2 init (0.02, residual 1/√2L)", "init_torch_default": "PyTorch defaults (Kaiming-uniform)",
    "init_std1": "std = 1 everywhere", "baseline": "baseline: warmup 50 + cosine to lr/10, wd 0.1, clip 1.0",
    "const_lr": "constant LR, no warmup", "no_warmup": "cosine without warmup", "no_wd": "baseline without weight decay",
    "batch16": "batch 16 (baseline, 600 steps)", "accum4": "batch 4 × accumulate 4 (= 16)", "batch4": "batch 4, no accumulation",
    "hi_raw": "LR 0.1: no warmup, no clipping", "hi_warmup_clip": "LR 0.1 + warmup 100 + clip 1.0",
    "hi_qknorm": "LR 0.1 + QK-norm only", "hi_qknorm_fixed": "LR 0.1 + QK-norm + warmup + clip",
    "var_block_2017": "2017 block (post-norm, LayerNorm, GELU, learned pos)", "var_block_2026": "2026 block (pre-norm, RMSNorm, SwiGLU, RoPE)",
    "var_gqa_kv2": "GQA, 2 KV heads", "var_gqa_kv1": "MQA (1 KV head)", "var_swa_16": "sliding window 16",
    "var_mla": "MLA (latent 16)", "var_moe_4x2": "MoE, 4 experts top-2", "var_nope": "no positional encoding",
}


@st.cache_data
def load() -> dict | None:
    if not RUNS.exists():
        return None
    return json.loads(RUNS.read_text(encoding="utf-8"))


def _need():
    d = load()
    if d is None:
        st.info("No saved training runs yet. Run `python tools/make_train_runs.py` (about 5 minutes on CPU).")
    return d


def _layout(fig, title, height=330, **kw):
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h"),
                      **kw)
    return fig


def _curves(d, keys, title, field="train_loss", x="step", height=330, ln_v=True, ymax=None):
    fig = go.Figure()
    for k in keys:
        r = d["runs"][k]
        fig.add_scatter(x=r[x], y=r[field], name=LABEL.get(k, k), mode="lines")
    if ln_v:
        fig.add_hline(y=LN_V, line_dash="dot", annotation_text="ln 256 (uniform)")
    if ymax:
        fig.update_yaxes(range=[None, ymax])
    return _layout(fig, title, height, xaxis_title="step", yaxis_title="loss (nats/byte)")


# ------------------------------------------------------------------------------------------------ S01
def viz_tdata():
    d = _need()
    tok = ByteTokenizer()
    text = (ROOT / "content" / "weeks" / "w10.md").read_text(encoding="utf-8")
    ids = tok.encode(text)
    c1, c2 = st.columns(2)
    start = c1.slider("Window start", 0, 2000, 400, 10, key="v-td-start")
    T = c1.slider("Sequence length T", 4, 16, 12, key="v-td-T")
    x, y = ids[start:start + T], ids[start + 1:start + T + 1]
    show = lambda i: repr(tok.decode([i]))[1:-1] or "∅"
    c1.dataframe(pd.DataFrame({"position t": range(T), "input x[t]": [show(i) for i in x.tolist()],
                               "target y[t] = x[t+1]": [show(i) for i in y.tolist()], "byte id": x.tolist()}),
                 hide_index=True, width="stretch")
    counts = pd.Series(ids.tolist()).value_counts().head(15)
    fig = go.Figure(go.Bar(x=[show(i) for i in counts.index], y=counts.values))
    c2.plotly_chart(_layout(fig, "Most frequent bytes in one lesson (space, e, t, …)", 300), width="stretch")
    if d:
        m = d["meta"]
        c2.caption(f"Corpus for every run in this track: {m['corpus']}; {m['train_tokens']:,} training and "
                   f"{m['val_tokens']:,} validation tokens (contiguous split). Each step sees {m['batch']}×{m['seq']} = "
                   f"{m['batch'] * m['seq']:,} tokens; {m['steps']} steps ≈ {m['batch'] * m['seq'] * m['steps'] / 1e6:.2f} M tokens.")


# ------------------------------------------------------------------------------------------------ S02
def viz_tinit():
    d = _need()
    if not d:
        return
    keys = ["init_gpt2", "init_torch_default", "init_std1"]
    c1, c2 = st.columns(2)
    fig = go.Figure(go.Bar(x=[LABEL[k] for k in keys], y=[d["runs"][k]["init_loss"] for k in keys],
                           text=[f"{d['runs'][k]['init_loss']:.2f}" for k in keys], textposition="outside"))
    fig.add_hline(y=LN_V, line_dash="dot", annotation_text="ln 256 = 5.55")
    c1.plotly_chart(_layout(fig, "Validation loss before any training", 330, yaxis_type="log"), width="stretch")
    c2.plotly_chart(_curves(d, keys, "First 200 steps with the same optimiser", ymax=8), width="stretch")
    st.caption("Same data, optimiser and schedule in all three runs. std = 1 starts with huge, confidently wrong "
               "logits and spends its first steps undoing them.")
    st.markdown("**Why GPT-2 scales the residual writes: the residual stream at initialisation, layer by layer** "
                "(computed live on a 32-layer model)")
    st.plotly_chart(residual_growth(), width="stretch")


@st.cache_data
def _residual_stds(scheme: str, layers: int = 32) -> list:
    torch.manual_seed(0)
    model = DecoderLM(ModelConfig(d_model=64, n_layers=layers, n_heads=4))
    if scheme == "gpt2":
        init_gpt2(model, layers)
    elif scheme == "gpt2_noscale":
        for m in model.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
    else:                                                     # PyTorch defaults for every Linear
        for m in model.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()
    stds = []
    hooks = [b.register_forward_hook(lambda mod, i, o: stds.append(float(o.std()))) for b in model.blocks]
    with torch.no_grad():
        model(torch.randint(0, 256, (4, 64), generator=torch.Generator().manual_seed(0)))
    for h in hooks:
        h.remove()
    return stds


def residual_growth():
    fig = go.Figure()
    for scheme, name in (("gpt2", "GPT-2: 0.02, residual writes × 1/√(2L)"), ("gpt2_noscale", "0.02 everywhere, no scaling"),
                         ("torch", "PyTorch Linear defaults")):
        stds = _residual_stds(scheme)
        fig.add_scatter(x=list(range(1, len(stds) + 1)), y=[v / stds[0] for v in stds], name=name)
    return _layout(fig, "Std of the residual stream after each block, relative to block 1", 320,
                   xaxis_title="block", yaxis_title="relative std")


# ------------------------------------------------------------------------------------------------ S03
def viz_tschedule():
    d = _need()
    c1, c2 = st.columns([1, 2])
    max_lr = c1.select_slider("max_lr", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2], 3e-3, key="v-ts-max")
    warm = c1.slider("warmup steps", 1, 300, 50, key="v-ts-w")
    total = c1.slider("total steps", 100, 2000, 600, 50, key="v-ts-t")
    floor = c1.slider("min_lr as a fraction of max_lr", 0.0, 0.5, 0.1, 0.05, key="v-ts-f")
    steps = list(range(total + 100))
    fig = go.Figure(go.Scatter(x=steps, y=[lr_at(s, max_lr, warm, total, max_lr * floor) for s in steps]))
    c2.plotly_chart(_layout(fig, "lr_at(step): linear warmup, cosine decay, then constant", 260,
                            xaxis_title="step", yaxis_title="learning rate"), width="stretch")
    if not d:
        return
    keys = ["baseline", "const_lr", "no_warmup", "no_wd"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("validation loss", "gradient norm before clipping"))
    for k in keys:
        r = d["runs"][k]
        fig.add_scatter(x=r["eval_step"], y=r["val_loss"], name=LABEL[k], legendgroup=k, row=1, col=1)
        fig.add_scatter(x=r["step"], y=r["grad_norm"], name=LABEL[k], legendgroup=k, showlegend=False, row=1, col=2)
    fig.update_yaxes(type="log", row=1, col=2)
    st.plotly_chart(_layout(fig, f"Same model and data, four optimiser settings ({d['meta']['long']:,} steps)", 380),
                    width="stretch")
    st.dataframe(pd.DataFrame([{"run": LABEL[k], "final val loss": d["runs"][k]["final_val"],
                                "best val loss": d["runs"][k]["best_val"]} for k in keys]),
                 hide_index=True, width="stretch")


# ------------------------------------------------------------------------------------------------ S04
def viz_taccum():
    d = _need()
    if not d:
        return
    keys = ["batch16", "accum4", "batch4"]
    c1, c2 = st.columns(2)
    c1.plotly_chart(_curves(d, keys, "Validation loss", field="val_loss", x="eval_step", ymax=4), width="stretch")
    fig = go.Figure()
    for k in keys:
        r = d["runs"][k]
        fig.add_scatter(x=r["step"], y=r["train_loss"], name=LABEL[k], mode="lines", opacity=0.8)
    c2.plotly_chart(_layout(fig, "Training loss per step (noise shrinks with the effective batch)", 330,
                            yaxis_range=[1.8, 4.0], xaxis_title="step"), width="stretch")
    f = {k: d["runs"][k]["final_val"] for k in keys}
    st.caption(f"Final validation loss: batch 16 {f['batch16']:.3f}, 4 × 4 accumulated {f['accum4']:.3f}, batch 4 "
               f"{f['batch4']:.3f}. Four micro-batches of 4, each loss divided by 4, give the gradient of one batch of 16 "
               "(the exercise's test checks that the update is identical); the accumulated run sees different random "
               "windows than the batch-16 run, so its curve differs by sampling noise only.")


# ------------------------------------------------------------------------------------------------ S05
def viz_teval():
    d = _need()
    if not d:
        return
    c1, c2 = st.columns(2)
    for col, k, title in ((c1, "baseline", "Full corpus: train and validation fall together"),
                          (c2, "tiny_data", "20 k training tokens, 1,000 steps: memorisation")):
        r = d["runs"][k]
        fig = go.Figure([go.Scatter(x=r["eval_step"], y=r["eval_train_loss"], name="train (fixed windows)"),
                         go.Scatter(x=r["eval_step"], y=r["val_loss"], name="validation")])
        best = min(range(len(r["val_loss"])), key=lambda i: r["val_loss"][i])
        fig.add_vline(x=r["eval_step"][best], line_dash="dot", annotation_text="best val")
        col.plotly_chart(_layout(fig, title, 320, xaxis_title="step", yaxis_title="loss"), width="stretch")
    b = d["runs"]["baseline"]["final_val"]
    st.markdown(f"Baseline after {d['meta']['steps']} steps: validation loss **{b:.3f}** nats/byte = perplexity "
                f"**{math.exp(b):.1f}** = **{b / math.log(2):.2f} bits/byte** (uniform: 8 bits/byte).")
    st.markdown("**Samples from the baseline during training** (prompt `The attention `, temperature 0.8, top-k 20):")
    for s in d["samples"]:
        st.code(f"step {s['step']:>4}: {s['text']!r}", language=None, wrap_lines=True)


# ------------------------------------------------------------------------------------------------ S06
VARIANT = {  # key: (name, what it is supposed to buy, how its cache grows with context)
    "block_2017": ("2017 block: post-norm, LayerNorm, GELU, learned positions", "the original recipe", "linear"),
    "block_2026": ("2026 block: pre-norm, RMSNorm, SwiGLU, RoPE (reference)", "the modern default", "linear"),
    "qk_norm": ("+ QK-norm", "stability at high learning rates (S08)", "linear"),
    "gqa_kv2": ("GQA, 2 KV heads", "2× smaller KV cache", "linear"),
    "gqa_kv1": ("MQA, 1 KV head", "4× smaller KV cache", "linear"),
    "mla": ("MLA, latent 16 + RoPE key 8", "compressed KV cache", "linear"),
    "swa_16": ("Sliding window, 16 tokens", "cache capped at the window", "capped"),
    "moe_4x2": ("MoE 4 experts top-2 (aux loss)", "more FFN capacity, same active compute", "linear"),
    "moe_auxfree": ("MoE 4 experts top-2 (DeepSeek aux-free)", "balanced experts without an aux loss", "linear"),
    "looped": ("Looped: 2 blocks run as 3 layers", "more depth per parameter", "linear"),
    "hybrid_mamba": ("Hybrid: Mamba layer + attention layer", "half the layers keep a fixed-size state", "half linear"),
    "nope": ("No positional encoding", "simplicity (a control)", "linear"),
}


def viz_tcompare():
    d = _need()
    if not d:
        return
    keys = [k for k in VARIANT if f"var_{k}" in d["runs"]]
    if not keys or "evals" not in d["runs"][f"var_{keys[0]}"]:
        st.info("Re-run `python tools/make_train_runs.py variants` to add accuracy, recall and latency evals.")
        return
    ref = d["runs"]["var_block_2026"]
    rows = []
    for k in keys:
        r, e = d["runs"][f"var_{k}"], d["runs"][f"var_{k}"]["evals"]
        rows.append({"variant": VARIANT[k][0], "meant to buy": VARIANT[k][1],
                     "val loss (3 seeds)": r["final_val"], "seed range": f"{min(r['seed_finals']):.3f}–{max(r['seed_finals']):.3f}",
                     "next-byte acc": e["acc"], "copy, 9 back": e.get("copy_9_back"),
                     "copy, 41 back": e.get("copy_41_back"),
                     "solved 9 / 41 back": (f"{sum(a > 0.9 for a in e['copy_9_back_seeds'])}/3 · "
                                            f"{sum(a > 0.9 for a in e['copy_41_back_seeds'])}/3") if "copy_9_back_seeds" in e else "",
                     "params": r["params"], "active / token": r["active_params"],
                     "cache at 224 tok": e["cache_bytes"], "cache vs ref": round(e["cache_bytes"] / ref["evals"]["cache_bytes"], 2),
                     "cache growth": VARIANT[k][2], "prefill 192 tok (ms)": round(e["prefill_ms"], 2),
                     "decode (ms/token)": round(e["decode_ms"], 2)})
    df = pd.DataFrame(rows)
    view = st.radio("Show", ["Scoreboard", "Quality", "Recall", "Memory & latency"], horizontal=True, key="v-tc-view")
    if view == "Scoreboard":
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"cache at 224 tok": st.column_config.NumberColumn(format="%d B")})
    elif view == "Quality":
        order = df.sort_values("val loss (3 seeds)")
        lo = [float(x.split("–")[0]) for x in order["seed range"]]
        hi = [float(x.split("–")[1]) for x in order["seed range"]]
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=("validation loss (lower is better)",
                                                                                "next-byte top-1 accuracy"))
        fig.add_bar(x=order["val loss (3 seeds)"], y=order["variant"], orientation="h", row=1, col=1, showlegend=False,
                    error_x=dict(type="data", symmetric=False, array=[h - m for h, m in zip(hi, order["val loss (3 seeds)"])],
                                 arrayminus=[m - l for m, l in zip(order["val loss (3 seeds)"], lo)]))
        fig.add_bar(x=order["next-byte acc"], y=order["variant"], orientation="h", row=1, col=2, showlegend=False)
        fig.update_xaxes(range=[min(lo) - 0.1, max(hi) + 0.05], row=1, col=1)
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(_layout(fig, f"After {d['meta']['mid']:,} steps (mean of 3 seeds; bars = min–max)", 460),
                        width="stretch")
    elif view == "Recall":
        if df["copy, 41 back"].isna().all():
            st.info("Run `python tools/make_train_runs.py copy` to add the copy-task recall eval.")
        else:
            fig = go.Figure()
            for L, color, off in ((9, "#4C78A8", -0.15), (41, "#F58518", 0.15)):
                xs, ys = [], []
                for i, k in enumerate(keys):
                    for a in d["runs"][f"var_{k}"]["evals"][f"copy_{L}_back_seeds"]:
                        xs.append(i + off); ys.append(a)
                fig.add_scatter(x=xs, y=ys, mode="markers", name=f"copy from {L} tokens back (each dot = a seed)",
                                marker=dict(size=10, color=color, opacity=0.8))
            fig.add_hline(y=1 / 63, line_dash="dot", annotation_text="chance (1/63)")
            fig.update_xaxes(tickvals=list(range(len(keys))), ticktext=[VARIANT[k][0] for k in keys], tickangle=-30)
            st.plotly_chart(_layout(fig, "Associative recall after 2,000 steps on the copy task, three seeds per variant", 480,
                                    yaxis_title="accuracy on the second copy", yaxis_range=[-0.03, 1.05]), width="stretch")
            solved = {k: sum(a > 0.9 for a in d["runs"][f"var_{k}"]["evals"]["copy_41_back_seeds"]) for k in keys}
            never = [VARIANT[k][0] for k, n in solved.items() if n == 0]
            always = [VARIANT[k][0] for k, n in solved.items() if n == 3]
            st.markdown(f"**Copying from 41 back** was solved by every seed of: {', '.join(always) or 'none'}. "
                        f"No seed solved it for: {', '.join(never) or 'none'}. The sliding window's failure is "
                        "structural (two layers × 16 tokens reach at most 32 back); for the others, a seed at chance "
                        "means the circuit had not formed in 2,000 steps, which is a statement about how easily that "
                        "architecture learns retrieval, not a hard limit.")
    else:
        fig = make_subplots(rows=1, cols=3, subplot_titles=("decode cache after 224 tokens (bytes)",
                                                            "decode time per token (ms)", "prefill 192 tokens (ms)"))
        for i, col in enumerate(("cache at 224 tok", "decode (ms/token)", "prefill 192 tok (ms)"), start=1):
            fig.add_bar(x=df[col], y=df["variant"], orientation="h", row=1, col=i, showlegend=False)
        fig.update_yaxes(autorange="reversed")
        fig.update_yaxes(showticklabels=False, row=1, col=2)
        fig.update_yaxes(showticklabels=False, row=1, col=3)
        st.plotly_chart(_layout(fig, "Measured on CPU, batch 1, one thread, fp32", 460), width="stretch")
        st.caption("At 100 k parameters, CPU latency is dominated by Python and kernel-launch overhead, so time "
                   "differences here are small and say little about large models. The cache column is what carries "
                   "over: decode on a GPU is memory-bandwidth-bound and reads the whole cache every token, so at a "
                   "7 B size and long context the cache ratio becomes the decode-speed and batch-size ratio "
                   "(Inference track S01–S04).")
    best = df.sort_values("val loss (3 seeds)").iloc[0]
    st.markdown(f"**Reading it.** Reference (2026 block) loss {ref['final_val']:.3f}; best mean: {best['variant']} "
                f"({best['val loss (3 seeds)']:.3f}). A difference only counts when the seed ranges don't overlap; "
                "the efficiency variants (GQA, MQA, MLA, sliding window, hybrid) are judged on whether they keep "
                "quality and recall while shrinking the cache.")


# ------------------------------------------------------------------------------------------------ S07
def viz_tscaling():
    d = _need()
    c1, c2 = st.columns([3, 2])
    if d:
        ws = sorted(int(k.split("_")[1]) for k in d["runs"] if k.startswith("width_"))
        n = [d["runs"][f"width_{w}"]["params"] for w in ws]
        loss = [d["runs"][f"width_{w}"]["final_val"] for w in ws]
        pl = d["meta"]["power_law"]
        xs = [min(n) * (max(n) / min(n)) ** (i / 40) for i in range(41)]
        fig = go.Figure([go.Scatter(x=n, y=loss, mode="markers+text", text=[f"d={w}" for w in ws],
                                    textposition="top center", name="trained (600 steps)"),
                         go.Scatter(x=xs, y=[pl["a"] * x ** -pl["alpha"] for x in xs], name=f"fit: L ∝ N^−{pl['alpha']:.3f}")])
        fig.update_xaxes(type="log", title="non-embedding parameters N")
        fig.update_yaxes(type="log", title="validation loss")
        c1.plotly_chart(_layout(fig, "Loss vs model size at a fixed token budget (log–log)", 360), width="stretch")
    c2.markdown("**Compute-optimal sizing (Chinchilla)**")
    exp = c2.slider("Training compute, 10^x FLOPs", 18.0, 26.0, 22.0, 0.5, key="v-tsc-c")
    k = c2.slider("Tokens per parameter", 5, 2000, 20, key="v-tsc-k")
    N, D = chinchilla_optimal(10 ** exp, k)
    c2.metric("Parameters N", f"{N / 1e9:.2f} B" if N >= 1e9 else f"{N / 1e6:.0f} M")
    c2.metric("Training tokens D", f"{D / 1e9:.0f} B" if D >= 1e9 else f"{D / 1e6:.0f} M")
    c2.caption("C = 6·N·D. k ≈ 20 is compute-optimal for training (Hoffmann et al. 2022); models meant for heavy "
               "inference are deliberately trained far beyond it (Llama 3 8B: about 15 T tokens, ≈ 1,900 per parameter).")


# ------------------------------------------------------------------------------------------------ S08
def viz_tdebug():
    d = _need()
    if not d:
        return
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, subplot_titles=("training loss", "gradient norm (log)",
                                                                            "learning rate"))
    for k in ("batch16", "hi_raw", "hi_warmup_clip", "hi_qknorm", "hi_qknorm_fixed"):
        r = d["runs"][k]
        fig.add_scatter(x=r["step"], y=r["train_loss"], name=LABEL[k], legendgroup=k, row=1, col=1)
        fig.add_scatter(x=r["step"], y=r["grad_norm"], name=LABEL[k], legendgroup=k, showlegend=False, row=2, col=1)
        fig.add_scatter(x=r["step"], y=r["lr"], name=LABEL[k], legendgroup=k, showlegend=False, row=3, col=1)
    fig.update_yaxes(type="log", row=2, col=1)
    fig.update_yaxes(type="log", row=3, col=1)
    fig.update_yaxes(range=[1.5, 6.5], row=1, col=1)
    st.plotly_chart(_layout(fig, "Read loss, gradient norm and learning rate together", 560), width="stretch")
    rows = [{"run": LABEL[k], "final val loss": d["runs"][k]["final_val"],
             "max gradient norm": max(x for x in d["runs"][k]["grad_norm"] if x is not None)}
            for k in ("batch16", "hi_raw", "hi_warmup_clip", "hi_qknorm", "hi_qknorm_fixed")]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Gradient norms are the maximum within each 5-step window, so single-step spikes stay visible. "
               "Compare each LR 0.1 run with the normal-LR baseline (batch 16, LR 3e-3).")


TRAIN_VIZ = {"tdata": viz_tdata, "tinit": viz_tinit, "tschedule": viz_tschedule, "taccum": viz_taccum,
             "teval": viz_teval, "tcompare": viz_tcompare, "tscaling": viz_tscaling, "tdebug": viz_tdebug}
