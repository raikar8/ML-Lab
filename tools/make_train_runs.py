"""Run the experiments shown in the "Train a small LLM" track and save their curves to content/build/train_runs.json.

Every chart in that track is a real training run on CPU (byte tokens, this app's own lesson text as the corpus), so
the app opens instantly instead of training while you watch. Re-run after changing tiny_tf (about 25 minutes on a 2-core CPU):

    python tools/make_train_runs.py             # everything (~40 min on a 2-core CPU)
    python tools/make_train_runs.py variants    # only the S06 variant comparison (~35 min)
    python tools/make_train_runs.py copy        # only the S06 copy-task recall eval (~12 min)
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tiny_tf.config import ModelConfig  # noqa: E402
from tiny_tf.model import DecoderLM, LoopedLM  # noqa: E402
from tiny_tf.train import (ByteTokenizer, Trainer, TrainConfig, active_params, count_params, fit_power_law,  # noqa: E402
                           copy_task, init_gpt2, latency, next_token_accuracy, split)

OUT = ROOT / "content" / "build" / "train_runs.json"
STEPS = 600
BASE = dict(d_model=64, n_layers=2, n_heads=4)


def corpus() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "content" / "weeks").glob("w*.md")))


def every(xs, k=5, how="mean"):
    """Aggregate each window of k steps (mean for losses and lr, max for gradient norms, so spikes stay visible)."""
    out = []
    for i in range(0, len(xs), k):
        w = [float(x) for x in xs[i:i + k] if math.isfinite(float(x))]
        out.append(round(max(w) if how == "max" else sum(w) / len(w), 4) if w else None)
    return out


def run(name, cfg_kw=None, train_kw=None, init="gpt2", data=None, log=True, seed=0, evals=False):
    torch.manual_seed(seed)
    kw = dict(cfg_kw or {})
    looped = kw.pop("looped", False)
    cfg = ModelConfig(**{**BASE, **kw})
    model = (LoopedLM if looped else DecoderLM)(cfg)
    if init == "gpt2":
        init_gpt2(model, cfg.n_layers)
    elif init == "torch_default":
        for m in model.modules():
            if hasattr(m, "reset_parameters") and not isinstance(m, torch.nn.Embedding):
                m.reset_parameters()
            elif isinstance(m, torch.nn.Embedding):
                torch.nn.init.normal_(m.weight)            # PyTorch's Embedding default: N(0, 1)
    elif init == "std1":
        for p in model.parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, std=1.0)
    tr_data, va_data = data or DATA
    tcfg = TrainConfig(**{"steps": STEPS, "eval_every": 25, "seed": seed, **(train_kw or {})})
    tr = Trainer(model, tr_data, va_data, tcfg, device="cpu")
    init_loss = tr.evaluate(va_data)
    t0 = time.perf_counter()
    h = tr.fit()
    finite = [x for x in h.val_loss if math.isfinite(x)]
    res = {"name": name, "cfg": cfg_kw or {}, "train": train_kw or {}, "init": init,
           "params": count_params(model), "active_params": active_params(model),
           "init_loss": round(init_loss, 4), "final_val": round(finite[-1], 4) if finite else None,
           "best_val": round(min(finite), 4) if finite else None, "tokens_per_s": round(h.tokens_per_s),
           "seconds": round(time.perf_counter() - t0, 1),
           "step": h.step[::5], "train_loss": every(h.train_loss), "lr": every(h.lr), "grad_norm": every(h.grad_norm, how="max"),
           "eval_step": h.eval_step, "val_loss": [round(x, 4) if math.isfinite(x) else None for x in h.val_loss],
           "eval_train_loss": [round(x, 4) if math.isfinite(x) else None for x in h.eval_train_loss]}
    if evals:
        res["evals"] = {"acc": round(next_token_accuracy(model, va_data), 4),
                        "latency": latency(model)}
    if log:
        print(f"{name:28s} params {res['params']:>8,}  val {res['final_val']}  {res['seconds']} s")
    return res, model


def samples_during_training():
    torch.manual_seed(0)
    model = init_gpt2(DecoderLM(ModelConfig(**BASE)), BASE["n_layers"])
    tr = Trainer(model, *DATA, TrainConfig(steps=2400, eval_every=10_000), device="cpu")
    out, tok = [], ByteTokenizer()
    for target in (0, 100, 300, 800, 2400):
        tr.fit(target)
        g = torch.Generator().manual_seed(0)
        ids = model.eval().generate(tok.encode("The attention ").unsqueeze(0), 90, temperature=0.8, top_k=20, generator=g)
        out.append({"step": target, "text": tok.decode(ids[0].tolist())})
        model.train()
    return out


LONG = 2400                         # long enough for the schedule to matter (~24 tokens per parameter)
MID = 1200

# Variants compared in S06: what each one is for, then the config that switches it on
VARIANTS = {
    "block_2017": ("2017 block", {"prenorm": False, "norm": "layernorm", "ffn": "gelu", "pos": "learned"}),
    "block_2026": ("2026 block (reference)", {}),
    "qk_norm": ("QK-norm (training stability)", {"qk_norm": True}),
    "gqa_kv2": ("GQA: 2× smaller KV cache", {"attention": "gqa", "n_kv_heads": 2}),
    "gqa_kv1": ("MQA: 4× smaller KV cache", {"attention": "gqa", "n_kv_heads": 1}),
    "mla": ("MLA: compressed latent KV cache", {"attention": "mla", "d_latent": 16, "d_rope": 8}),
    "swa_16": ("Sliding window: cache capped at 16 tokens", {"attention": "swa", "n_kv_heads": 4, "window": 16}),
    "moe_4x2": ("MoE (aux loss): 2× FFN capacity, same active compute", {"ffn": "moe", "n_experts": 4, "top_k": 2}),
    "moe_auxfree": ("MoE (DeepSeek aux-free routing)", {"ffn": "moe", "n_experts": 4, "top_k": 2, "router": "aux_free"}),
    "looped": ("Looped: 3 layers of compute from 2 blocks of weights",
               {"looped": True, "n_prelude": 0, "n_core": 1, "n_coda": 1, "n_loops": 2}),
    "hybrid_mamba": ("Hybrid: 1 Mamba + 1 attention layer (constant-size state)", {"layer_pattern": "MA"}),
    "nope": ("No positional encoding", {"pos": "none"}),
}


def variants_section(runs):
    for k, (_, v) in VARIANTS.items():
        seeds = [run(f"var_{k}_s{sd}", cfg_kw=v, train_kw={"steps": MID}, seed=sd, evals=True)[0] for sd in (0, 1, 2)]
        r = dict(seeds[0])
        r["seed_finals"] = [x["final_val"] for x in seeds]
        r["final_val"] = round(sum(r["seed_finals"]) / 3, 4)
        mean = lambda f: round(sum(f(x["evals"]) for x in seeds) / 3, 4)
        r["evals"] = {"acc": mean(lambda e: e["acc"]),
                      "prefill_ms": mean(lambda e: e["latency"]["prefill_ms"]),
                      "decode_ms": mean(lambda e: e["latency"]["decode_ms_per_token"]),
                      "cache_bytes": seeds[0]["evals"]["latency"]["cache_bytes"],
                      "context": seeds[0]["evals"]["latency"]["context"],
                      "per_seed": [x["evals"] for x in seeds]}
        runs[f"var_{k}"] = r


def copy_section(runs):
    """S06 recall eval: a fresh model of each variant trained on the copy task (3 seeds)."""
    for k, (_, v) in VARIANTS.items():
        res = []
        for sd in (0, 1, 2):
            kw = dict(v)
            looped = kw.pop("looped", False)
            torch.manual_seed(sd)
            cfg = ModelConfig(**{**BASE, **kw})
            model = init_gpt2((LoopedLM if looped else DecoderLM)(cfg), cfg.n_layers)
            t1 = time.perf_counter()
            res.append(copy_task(model, seed=sd))
            print(f"copy {k:14s} seed {sd}: {res[-1]}  {time.perf_counter() - t1:.0f} s", flush=True)
        e = runs[f"var_{k}"]["evals"]
        for name in res[0]:
            e[name] = round(sum(r[name] for r in res) / len(res), 4)
            e[name + "_seeds"] = [round(r[name], 4) for r in res]


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else "all"      # all | variants (re-run S06 only, keep the rest)
    text = corpus()
    tokens = ByteTokenizer().encode(text)
    DATA = split(tokens, 0.1)
    t0 = time.time()
    if only == "copy":
        out = json.loads(OUT.read_text(encoding="utf-8"))
        copy_section(out["runs"])
        OUT.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        print(f"added copy-task evals to {OUT} in {(time.time() - t0) / 60:.1f} min")
        sys.exit(0)
    if only == "variants":
        out = json.loads(OUT.read_text(encoding="utf-8"))
        runs = out["runs"]
        for k in [k for k in runs if k.startswith("var_")]:
            del runs[k]
        variants_section(runs)
        copy_section(runs)
        out["meta"]["variants_minutes"] = round((time.time() - t0) / 60, 1)
        OUT.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        print(f"updated variants in {OUT} in {out['meta']['variants_minutes']} min")
        sys.exit(0)
    runs = {}
    # S02 initialisation (short runs on the base model)
    for init in ("gpt2", "torch_default", "std1"):
        runs[f"init_{init}"] = run(f"init_{init}", init=init, train_kw={"steps": 300})[0]
    # S03 schedule and weight decay, long runs
    runs["baseline"] = run("baseline", train_kw={"steps": LONG})[0]
    runs["const_lr"] = run("const_lr", train_kw={"steps": LONG, "warmup": 1, "min_lr": 3e-3})[0]
    runs["no_warmup"] = run("no_warmup", train_kw={"steps": LONG, "warmup": 1})[0]
    runs["no_wd"] = run("no_wd", train_kw={"steps": LONG, "weight_decay": 0.0})[0]
    # S04 gradient accumulation (600 steps)
    runs["batch16"] = run("batch16")[0]
    runs["accum4"] = run("accum4", train_kw={"batch": 4, "accum": 4})[0]
    runs["batch4"] = run("batch4", train_kw={"batch": 4})[0]
    # S05 overfitting on a tiny training set
    small = (DATA[0][:20_000], DATA[1])
    runs["tiny_data"] = run("tiny_data", data=small, train_kw={"steps": 1000, "min_lr": 3e-3, "weight_decay": 0.0})[0]
    # S06 variants: same steps and tokens, three seeds each, with accuracy, recall and latency evals
    variants_section(runs)
    copy_section(runs)
    # S07 width sweep for a small scaling law (same steps and tokens)
    widths = [16, 24, 32, 48, 64, 96]
    for d in widths:
        runs[f"width_{d}"] = run(f"width_{d}", cfg_kw={"d_model": d, "n_heads": max(1, d // 16)}, train_kw={"steps": MID})[0]
    a, alpha = fit_power_law([runs[f"width_{d}"]["params"] for d in widths], [runs[f"width_{d}"]["final_val"] for d in widths])
    # S08 instability at a 33× learning rate, and the fixes
    hi = {"max_lr": 1e-1, "min_lr": 1e-2}
    runs["hi_raw"] = run("hi_raw", train_kw={**hi, "warmup": 1, "clip": None})[0]
    runs["hi_warmup_clip"] = run("hi_warmup_clip", train_kw={**hi, "warmup": 100, "clip": 1.0})[0]
    runs["hi_qknorm"] = run("hi_qknorm", cfg_kw={"qk_norm": True}, train_kw={**hi, "warmup": 1, "clip": None})[0]
    runs["hi_qknorm_fixed"] = run("hi_qknorm_fixed", cfg_kw={"qk_norm": True}, train_kw={**hi, "warmup": 100, "clip": 1.0})[0]
    out = {"meta": {"corpus": "this app's weekly lessons (content/weeks/*.md), UTF-8 bytes",
                    "corpus_sha1": hashlib.sha1(text.encode()).hexdigest()[:12], "train_tokens": len(DATA[0]),
                    "val_tokens": len(DATA[1]), "steps": STEPS, "long": LONG, "mid": MID, "batch": 16, "seq": 64,
                    "base": BASE, "torch": torch.__version__, "device": "cpu",
                    "minutes": round((time.time() - t0) / 60, 1), "power_law": {"a": a, "alpha": alpha}},
           "runs": runs, "samples": samples_during_training()}
    OUT.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KiB) in {out['meta']['minutes']} min; power law α = {alpha:.3f}")
