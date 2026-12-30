"""Training a small language model end to end: data → init → optimiser → loop → evaluation → comparisons → scaling.

Everything the "Train a small LLM" track builds, in one place, usable as a library or from the command line:

    python -m tiny_tf.train --data input.txt --steps 2000 --d 128 --layers 4 --heads 4 --seq 128
    python -m tiny_tf.train --data input.txt --attention gqa --kv-heads 1 --ffn moe   # any tiny_tf variant

Byte-level tokens (vocabulary 256), so any UTF-8 text file works without a tokenizer download. Runs on CPU, CUDA or
Apple MPS; bf16 autocast on GPUs that support it.
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn

from .config import ModelConfig
from .ffn import TopKMoE
from .model import DecoderLM

# ---------------------------------------------------------------------------------------------- S01 data
class ByteTokenizer:
    """UTF-8 bytes as tokens: vocabulary 256, lossless, no training. GPT-2 starts from bytes too (byte-level BPE)."""

    vocab_size = 256

    def encode(self, text: str) -> torch.Tensor:
        return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)

    def decode(self, ids) -> str:
        return bytes(int(i) for i in ids).decode("utf-8", errors="replace")


def split(tokens: torch.Tensor, val_frac: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """Contiguous split: the validation text is a different stretch of the corpus, never seen in training."""
    n = int(len(tokens) * (1 - val_frac))
    return tokens[:n], tokens[n:]


def get_batch(data: torch.Tensor, batch: int, seq: int, generator: torch.Generator | None = None,
              device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """B random windows of length T+1: inputs are tokens [i, i+T), targets the same window shifted by one."""
    i = torch.randint(0, len(data) - seq, (batch,), generator=generator)       # last valid start: len − seq − 1
    x = torch.stack([data[j:j + seq] for j in i.tolist()])
    y = torch.stack([data[j + 1:j + seq + 1] for j in i.tolist()])
    return x.to(device), y.to(device)


# ---------------------------------------------------------------------------------------------- S02 init and checks
RESIDUAL_OUT = ("wo", "down", "w2", "out_proj")      # layers that write into the residual stream


def init_gpt2(model: nn.Module, n_layers: int, std: float = 0.02) -> nn.Module:
    """GPT-2 initialisation: N(0, 0.02) everywhere, biases zero, and residual output projections scaled by
    1/sqrt(2·n_layers) so the residual stream's variance doesn't grow with depth (two writes per block)."""
    for name, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            s = std / math.sqrt(2 * n_layers) if name.split(".")[-1] in RESIDUAL_OUT else std
            nn.init.normal_(m.weight, std=s)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
    return model


def expected_init_loss(vocab_size: int) -> float:
    """A model that predicts the uniform distribution has cross-entropy ln V."""
    return math.log(vocab_size)


def grad_norms(model: nn.Module) -> dict[str, float]:
    return {n: p.grad.norm().item() for n, p in model.named_parameters() if p.grad is not None}


# ---------------------------------------------------------------------------------------------- S03 optimiser
def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Decay matrices (dim >= 2: linear and embedding weights); never decay gains, biases or other vectors."""
    seen, decay, no_decay = set(), [], []
    for p in model.parameters():                       # tied weights appear once
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        (decay if p.dim() >= 2 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step: int, max_lr: float, warmup: int, total: int, min_lr: float = 0.0) -> float:
    """Linear warmup to max_lr over `warmup` steps, then cosine decay to min_lr at `total`, constant after."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------------------------- S04 the loop
@dataclass
class TrainConfig:
    steps: int = 600
    batch: int = 16
    seq: int = 64
    accum: int = 1                 # micro-batches per optimiser step (effective batch = batch · accum)
    max_lr: float = 3e-3
    min_lr: float = 3e-4
    warmup: int = 50
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    clip: float | None = 1.0
    eval_every: int = 50
    eval_batches: int = 8
    seed: int = 0
    amp: bool = True               # bf16 autocast when the device supports it
    aux_weight: float = 0.01       # MoE load-balancing loss weight


@dataclass
class History:
    step: list = field(default_factory=list)
    train_loss: list = field(default_factory=list)
    lr: list = field(default_factory=list)
    grad_norm: list = field(default_factory=list)
    eval_step: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    eval_train_loss: list = field(default_factory=list)
    tokens_per_s: float = 0.0


class Trainer:
    """A complete, resumable training loop for any tiny_tf model."""

    def __init__(self, model: nn.Module, train_data: torch.Tensor, val_data: torch.Tensor,
                 cfg: TrainConfig = TrainConfig(), device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        self.model, self.cfg = model.to(self.device), cfg
        self.train_data, self.val_data = train_data, val_data
        self.opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.max_lr, betas=cfg.betas,
                                     fused=self.device == "cuda")
        self.gen = torch.Generator().manual_seed(cfg.seed)       # batch sampling, part of the checkpoint
        self.step = 0
        self.history = History()
        use_bf16 = cfg.amp and self.device == "cuda" and torch.cuda.is_bf16_supported()
        self.autocast = (torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else None)

    def loss_on(self, x, y):
        if self.autocast is None:
            return self.model.loss(x, y, aux_weight=self.cfg.aux_weight)
        with self.autocast:
            return self.model.loss(x, y, aux_weight=self.cfg.aux_weight)

    def train_step(self) -> tuple[float, float]:
        """One optimiser step over `accum` micro-batches. Returns (mean loss, grad norm before clipping)."""
        c = self.cfg
        for g in self.opt.param_groups:
            g["lr"] = lr_at(self.step, c.max_lr, c.warmup, c.steps, c.min_lr)
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(c.accum):
            x, y = get_batch(self.train_data, c.batch, c.seq, self.gen, self.device)
            loss = self.loss_on(x, y) / c.accum                  # mean over the effective batch
            loss.backward()
            total += loss.item()
        params = [p for p in self.model.parameters() if p.grad is not None]
        gnorm = torch.nn.utils.clip_grad_norm_(params, c.clip if c.clip else float("inf")).item()
        self.opt.step()
        self.step += 1
        return total, gnorm

    @torch.no_grad()
    def evaluate(self, data: torch.Tensor, batches: int | None = None) -> float:
        """Mean loss over a fixed set of windows (same windows every call, so evaluations are comparable)."""
        was_training = self.model.training
        self.model.eval()
        g = torch.Generator().manual_seed(1234)
        losses = [self.loss_on(*get_batch(data, self.cfg.batch, self.cfg.seq, g, self.device)).item()
                  for _ in range(batches or self.cfg.eval_batches)]
        self.model.train(was_training)
        return sum(losses) / len(losses)

    def fit(self, steps: int | None = None, log=None) -> History:
        h, c = self.history, self.cfg
        end = steps if steps is not None else c.steps
        t0, tokens = time.perf_counter(), 0
        while self.step < end:
            loss, gnorm = self.train_step()
            tokens += c.batch * c.seq * c.accum
            h.step.append(self.step); h.train_loss.append(loss); h.grad_norm.append(gnorm)
            h.lr.append(self.opt.param_groups[0]["lr"])
            if self.step % c.eval_every == 0 or self.step == end:
                h.eval_step.append(self.step)
                h.val_loss.append(self.evaluate(self.val_data))
                h.eval_train_loss.append(self.evaluate(self.train_data))
                if log:
                    log(f"step {self.step:5d}  train {h.eval_train_loss[-1]:.3f}  val {h.val_loss[-1]:.3f}  "
                        f"lr {h.lr[-1]:.2e}  |g| {gnorm:.2f}")
        h.tokens_per_s = tokens / max(1e-9, time.perf_counter() - t0)
        return h

    # ---- checkpoint and exact resume ----
    def state_dict(self) -> dict:
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict(), "step": self.step,
                "gen": self.gen.get_state(), "cfg": asdict(self.cfg), "history": asdict(self.history)}

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        self.step = state["step"]
        self.gen.set_state(state["gen"])
        self.history = History(**state["history"])


# ---------------------------------------------------------------------------------------------- S05 evaluation
def perplexity(loss_nats: float) -> float:
    return math.exp(loss_nats)


def bits_per_byte(loss_nats_per_token: float, bytes_per_token: float = 1.0) -> float:
    """Tokenizer-independent: convert nats/token to bits/byte so models with different vocabularies compare."""
    return loss_nats_per_token / math.log(2) / bytes_per_token


# ---------------------------------------------------------------------------------------------- S06 evals
@torch.no_grad()
def next_token_accuracy(model: nn.Module, data: torch.Tensor, batch: int = 16, seq: int = 64, n_batches: int = 8,
                        seed: int = 1234) -> float:
    """Top-1 accuracy of the next-token prediction on fixed validation windows."""
    model.eval()
    g, hits, total = torch.Generator().manual_seed(seed), 0, 0
    for _ in range(n_batches):
        x, y = get_batch(data, batch, seq, g)
        hits += (model(x).argmax(-1) == y).sum().item()
        total += y.numel()
    return hits / total


def copy_batch(batch: int, length: int, vocab: int = 64, generator: torch.Generator | None = None):
    """Associative-recall task: a random segment, a separator (token 0), then the same segment again. The second copy
    can only be predicted by finding the matching token `length + 1` positions back and copying its successor."""
    seg = torch.randint(1, vocab, (batch, length), generator=generator)
    x = torch.cat([seg, torch.zeros(batch, 1, dtype=torch.long), seg], 1)
    return x[:, :-1], x[:, 1:]


def copy_task(model: nn.Module, steps: int = 2000, lengths=(8, 40), lr: float = 3e-3, seed: int = 0) -> dict:
    """Train a fresh model on the copy task (segment lengths drawn from `lengths`) and return its accuracy on the
    second copy for each length. Chance is 1/63. Tests what a variant can retrieve from far back in its context."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(param_groups(model, 0.0), lr=lr, betas=(0.9, 0.95))
    model.train()
    for step in range(steps):
        L = lengths[step % len(lengths)]
        x, y = copy_batch(16, L, generator=g)
        loss = model.loss(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    out = {}
    with torch.no_grad():
        for L in lengths:
            x, y = copy_batch(256, L, generator=torch.Generator().manual_seed(10_000 + L))
            out[f"copy_{L + 1}_back"] = (model(x).argmax(-1)[:, L + 1:] == y[:, L + 1:]).float().mean().item()
    return out


def cache_bytes(cache) -> int:
    """Bytes held by a model's decode cache (K/V, latents or recurrent states), excluding position indices."""
    total = 0
    for c in cache:
        for name, t in vars(c).items():
            if torch.is_tensor(t) and name != "pos":
                total += t.numel() * t.element_size()
    return total


@torch.no_grad()
def latency(model: nn.Module, prompt_len: int = 192, new_tokens: int = 32, repeats: int = 5) -> dict:
    """Batch-1 CPU latency: prefill time for the prompt, median per-token decode time with the cache, and the cache's
    size after the whole sequence. Single-threaded, so numbers compare across variants."""
    import statistics
    model.eval()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        prompt = torch.randint(0, model.cfg.vocab_size, (1, prompt_len), generator=torch.Generator().manual_seed(0))
        pre = []
        for _ in range(repeats):
            cache = model.new_cache()
            t0 = time.perf_counter()
            logits = model(prompt, cache)
            pre.append(time.perf_counter() - t0)
        steps = []
        for _ in range(new_tokens):
            nxt = logits[:, -1:].argmax(-1)
            t0 = time.perf_counter()
            logits = model(nxt, cache)
            steps.append(time.perf_counter() - t0)
        return {"prefill_ms": 1e3 * statistics.median(pre), "decode_ms_per_token": 1e3 * statistics.median(steps),
                "cache_bytes": cache_bytes(cache), "context": prompt_len + new_tokens}
    finally:
        torch.set_num_threads(threads)


# ---------------------------------------------------------------------------------------------- S07 scaling
def count_params(model: nn.Module, non_embedding: bool = True) -> int:
    """Kaplan et al. count non-embedding parameters; tied weights are counted once."""
    seen, n = set(), 0
    emb = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)} if non_embedding else set()
    for p in model.parameters():
        if id(p) in seen or id(p) in emb:
            continue
        seen.add(id(p))
        n += p.numel()
    return n


def active_params(model: nn.Module) -> int:
    """Non-embedding parameters used per token: for MoE only top_k (+ shared) experts of each layer count."""
    n = count_params(model)
    for m in model.modules():
        if isinstance(m, TopKMoE):
            per_expert = sum(p.numel() for p in m.experts[0].parameters())
            n -= (m.n_experts - m.top_k) * per_expert
    return n


def train_flops(n_params: int, tokens: int) -> float:
    """C ≈ 6·N·D: forward 2N FLOPs per token, backward twice that."""
    return 6.0 * n_params * tokens


def chinchilla_optimal(compute: float, tokens_per_param: float = 20.0) -> tuple[float, float]:
    """With C = 6·N·D and D = k·N (k ≈ 20, Hoffmann et al. 2022): N = sqrt(C / 6k), D = k·N."""
    n = math.sqrt(compute / (6.0 * tokens_per_param))
    return n, tokens_per_param * n


def fit_power_law(x, y) -> tuple[float, float]:
    """Least squares on log y = log a − α log x; returns (a, α) for y = a·x^(−α)."""
    lx = torch.log(torch.as_tensor(x, dtype=torch.float64))
    ly = torch.log(torch.as_tensor(y, dtype=torch.float64))
    A = torch.stack([torch.ones_like(lx), -lx], 1)
    sol = torch.linalg.lstsq(A, ly.unsqueeze(1)).solution.squeeze(1)
    return float(torch.exp(sol[0])), float(sol[1])


# ---------------------------------------------------------------------------------------------- command line
def build_model(args) -> DecoderLM:
    cfg = ModelConfig(d_model=args.d, n_layers=args.layers, n_heads=args.heads, max_seq_len=max(256, args.seq),
                      attention=args.attention, n_kv_heads=args.kv_heads, ffn=args.ffn, norm=args.norm,
                      pos=args.pos, window=args.window)
    return init_gpt2(DecoderLM(cfg), args.layers)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train a small tiny_tf language model on a text file (byte tokens).")
    ap.add_argument("--data", required=True, help="a UTF-8 text file, e.g. Tiny Shakespeare (~1 MB)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--attention", default="mha")
    ap.add_argument("--kv-heads", type=int, default=None)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--ffn", default="swiglu")
    ap.add_argument("--norm", default="rmsnorm")
    ap.add_argument("--pos", default="rope")
    ap.add_argument("--out", default="tiny_lm.pt", help="checkpoint path (resumes if it exists)")
    ap.add_argument("--sample", default="\n", help="prompt for a sample at the end")
    a = ap.parse_args(argv)
    tok = ByteTokenizer()
    train, val = split(tok.encode(Path(a.data).read_text(encoding="utf-8")))
    model = build_model(a)
    tcfg = TrainConfig(steps=a.steps, batch=a.batch, seq=a.seq, accum=a.accum, max_lr=a.lr, min_lr=a.lr / 10,
                       warmup=a.warmup, eval_every=max(1, a.steps // 20))
    tr = Trainer(model, train, val, tcfg)
    if Path(a.out).exists():
        tr.load_state_dict(torch.load(a.out, map_location=tr.device, weights_only=False))
        print(f"resumed from {a.out} at step {tr.step}")
    print(f"{count_params(model):,} non-embedding parameters on {tr.device}; "
          f"{len(train):,} training tokens; initial loss should be ≈ {expected_init_loss(256):.2f}")
    h = tr.fit(log=print)
    torch.save(tr.state_dict(), a.out)
    print(f"{h.tokens_per_s:,.0f} tokens/s; val perplexity {perplexity(h.val_loss[-1]):.2f}, "
          f"{bits_per_byte(h.val_loss[-1]):.3f} bits/byte; checkpoint saved to {a.out}")
    prompt = tok.encode(a.sample).unsqueeze(0).to(tr.device)
    out = model.eval().generate(prompt, 300, temperature=0.8, top_k=50)
    print("---- sample ----\n" + tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
