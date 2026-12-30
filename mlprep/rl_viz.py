"""Live charts for the RL course, computed with the reference solutions and tiny_rl environments."""
from __future__ import annotations

import importlib.util
import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .content import SOL_DIR


def _sol(key: str):
    spec = importlib.util.spec_from_file_location(f"sol_{key}", SOL_DIR / f"{key}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fig(title, height=320, **kw):
    f = go.Figure()
    f.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40, b=10), **kw)
    return f


@st.cache_data(show_spinner="Running the bandit testbed…")
def _regret():
    from tiny_rl.envs import BernoulliBandit
    m = _sol("r1_bandits")
    probs = [0.2, 0.45, 0.5, 0.55, 0.7]
    out = {}
    for method in ("eps", "ucb", "thompson"):
        runs = [m.run(BernoulliBandit(probs, np.random.default_rng(100 + s)), method, 2000, np.random.default_rng(s))
                for s in range(10)]
        out[method] = np.mean(runs, 0)
    return out


def bandits():
    reg = _regret()
    f = _fig("Cumulative regret, 5-armed Bernoulli bandit (mean of 10 seeds)", xaxis_title="round")
    for name, label in (("eps", "ε-greedy (ε=0.1)"), ("ucb", "UCB (c=2)"), ("thompson", "Thompson sampling")):
        f.add_scatter(y=reg[name], name=label)
    st.plotly_chart(f, width="stretch")
    st.caption("ε-greedy keeps exploring at a fixed rate, so its regret grows linearly. Thompson's grows roughly "
               "logarithmically. UCB with a large c over-explores early on, then flattens.")


def dp():
    from tiny_rl.envs import GridMDP
    m = _sol("r1_dp")
    g = GridMDP(4, 4, holes=(5, 7, 11, 12), slip=2 / 3)
    k = st.slider("Value-iteration sweep", 1, 60, 5, key="rl-dp-k")
    v = np.zeros(g.nS)
    for _ in range(k):
        v = m.q_from_v(g.P, v, 0.95, g.nS, 4).max(1)
    pi = m.q_from_v(g.P, v, 0.95, g.nS, 4).argmax(1)
    arrows = np.array(["↑", "→", "↓", "←"])[pi]
    text = [[("H" if r * 4 + c in g.holes else "G" if r * 4 + c == g.goal else arrows[r * 4 + c]) + f"<br>{v[r * 4 + c]:.2f}"
             for c in range(4)] for r in range(4)]
    f = go.Figure(go.Heatmap(z=v.reshape(4, 4), text=text, texttemplate="%{text}", colorscale="Blues", showscale=False))
    f.update_layout(title=f"Slippery 4×4 grid (FrozenLake-like), γ=0.95, after {k} sweeps", height=360,
                    yaxis_autorange="reversed", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(f, width="stretch")
    st.caption("Values spread backwards from the goal one sweep at a time; the greedy arrows stop changing long before "
               "the values converge. That is why policy iteration needs so few iterations.")


@st.cache_data(show_spinner="Training Q-learning and SARSA on CliffWalking…")
def _cliff():
    from tiny_rl.envs import CliffWalking
    m = _sol("r1_td")
    curves = {"Q-learning": [], "SARSA": []}
    paths = {}
    for seed in range(1, 6):
        Qq, rq = m.q_learning(CliffWalking(), 500, 0.5, 1.0, 0.1, np.random.default_rng(seed))
        Qs, rs = m.sarsa(CliffWalking(), 500, 0.5, 1.0, 0.1, np.random.default_rng(seed))
        curves["Q-learning"].append(rq); curves["SARSA"].append(rs)
        if seed == 1:
            paths = {"Q-learning": CliffWalking.greedy_path(Qq), "SARSA": CliffWalking.greedy_path(Qs)}
    return {k: np.mean(v, 0) for k, v in curves.items()}, paths


def cliff():
    curves, paths = _cliff()
    c1, c2 = st.columns(2)
    grid = np.zeros((4, 12)); grid[3, 1:11] = -1
    f = go.Figure(go.Heatmap(z=grid, colorscale=[[0, "#d33"], [1, "#eee"]], showscale=False))
    for name, color in (("Q-learning", "#1f77b4"), ("SARSA", "#2ca02c")):
        rc = [divmod(s, 12) for s in paths[name]]
        f.add_scatter(x=[c for _, c in rc], y=[r for r, _ in rc], mode="lines+markers", name=name, line=dict(color=color))
    f.update_layout(title="Greedy paths (red = cliff)", height=260, yaxis_autorange="reversed",
                    margin=dict(l=10, r=10, t=40, b=10))
    c1.plotly_chart(f, width="stretch")
    f = _fig("Reward per episode while learning (ε = 0.1, 5 seeds)", xaxis_title="episode", height=260)
    k = 10
    for name, y in curves.items():
        f.add_scatter(y=np.convolve(y, np.ones(k) / k, "valid"), name=name)
    f.update_yaxes(range=[-150, 0])
    c2.plotly_chart(f, width="stretch")
    st.caption("Q-learning learns the optimal edge path but keeps falling off while exploring; SARSA learns the value of "
               "its ε-greedy behaviour and walks one row further away, earning more during training.")


def overestimation():
    ks = [1, 2, 4, 8, 16, 32, 64]
    rng = np.random.default_rng(0)
    bias = [float(np.mean(rng.normal(0, 1, size=(20000, k)).max(1))) for k in ks]
    f = _fig("Maximisation bias: E[max of k noisy estimates] when every true value is 0", xaxis_title="actions k",
             xaxis_type="log")
    f.add_scatter(x=ks, y=bias, mode="lines+markers", name="vanilla max (DQN target)")
    f.add_scatter(x=ks, y=[0] * len(ks), name="Double estimator (unbiased)", line=dict(dash="dot"))
    st.plotly_chart(f, width="stretch")
    st.caption("With unit noise, the max over 16 equally good actions is about +1.8 too high. Double DQN selects with one "
               "network and evaluates with the other, removing the bias.")


def gae():
    ls = np.arange(30)
    f = _fig("GAE weight on the TD error l steps ahead: (γλ)^l, γ = 0.99", xaxis_title="l")
    for lam in (0.0, 0.5, 0.9, 0.95, 1.0):
        f.add_scatter(x=ls, y=(0.99 * lam) ** ls, name=f"λ = {lam}")
    st.plotly_chart(f, width="stretch")
    st.caption("λ = 0 trusts the critic after one step (low variance, biased); λ = 1 sums the real rewards to the end "
               "(unbiased, high variance).")


def ppo():
    r = np.linspace(0.2, 2.0, 400)
    eps = st.slider("Clip ε", 0.05, 0.5, 0.2, 0.05, key="rl-ppo-eps")
    f = _fig("PPO surrogate min(r·A, clip(r)·A) against the probability ratio r", xaxis_title="r = π_new / π_old")
    for A, name in ((1.0, "advantage A = +1"), (-1.0, "advantage A = −1")):
        f.add_scatter(x=r, y=np.minimum(r * A, np.clip(r, 1 - eps, 1 + eps) * A), name=name)
    f.add_vline(x=1 - eps, line_dash="dot"); f.add_vline(x=1 + eps, line_dash="dot")
    st.plotly_chart(f, width="stretch")
    st.caption("Flat regions have zero gradient: once an action's probability has moved more than ε in the direction its "
               "advantage wants, PPO stops pushing.")


def dpo():
    margin = np.linspace(-6, 6, 200)
    f = _fig("DPO loss vs implicit reward margin β[(log π/π_ref)_chosen − (log π/π_ref)_rejected]", xaxis_title="margin")
    f.add_scatter(x=margin, y=np.log1p(np.exp(-margin)), name="−log σ(margin)")
    f.add_scatter(x=margin, y=1 / (1 + np.exp(margin)), name="gradient weight σ(−margin)")
    st.plotly_chart(f, width="stretch")
    st.caption("Pairs the model already ranks correctly (large margin) barely contribute; mis-ranked pairs get the largest "
               "updates. At margin 0 (policy = reference) the loss is ln 2.")


def grpo():
    m = _sol("r4_llm_rl")
    import torch
    c1, c2 = st.columns(2)
    g = 8
    correct = c1.slider("Correct answers in a group of 8", 0, 8, 2, key="rl-grpo-c")
    r = torch.tensor([1.0] * correct + [0.0] * (g - correct))
    f = _fig("Per-response advantages for one prompt", height=300)
    f.add_bar(y=m.grpo_advantages(r, g).numpy(), name="GRPO (÷ std)")
    f.add_bar(y=m.grpo_advantages(r, g, scale=False).numpy(), name="Dr. GRPO (no ÷ std)")
    f.add_bar(y=m.rloo_advantages(r, g).numpy(), name="RLOO (leave-one-out)")
    c1.plotly_chart(f, width="stretch")
    rng = np.random.default_rng(0)
    p_base = rng.beta(0.4, 1.6, size=500)
    p_rl = np.where(p_base > 0.08, np.minimum(1, p_base * 2.5), p_base * 0.2)
    ks = [1, 2, 4, 8, 16, 32, 64, 128]
    n = 256
    f = _fig("pass@k (illustrative simulation of Yue et al.'s finding)", xaxis_type="log", xaxis_title="k", height=300)
    for name, p in (("base model", p_base), ("after RLVR (sharpened)", p_rl)):
        c = np.round(p * n).astype(int)
        f.add_scatter(x=ks, y=[np.mean([m.pass_at_k(n, int(ci), k) for ci in c]) for k in ks], name=name, mode="lines+markers")
    c2.plotly_chart(f, width="stretch")
    st.caption("Left: with all-correct or all-wrong groups every advantage is 0, so the prompt teaches nothing. Right: a "
               "toy model of the ICML 2025 result. Sharpening raises pass@1, but problems the base model solved only "
               "rarely become even rarer, so at large k the base model covers more.")


VIZ = {("R1", 1): bandits, ("R1", 3): dp, ("R1", 5): cliff, ("R2", 3): overestimation, ("R3", 2): gae, ("R3", 3): ppo,
       ("R4", 3): dpo, ("R4", 4): grpo}


def show(key, day) -> None:
    fn = VIZ.get((str(key), day))
    if fn is not None:
        st.subheader("See it")
        fn()
