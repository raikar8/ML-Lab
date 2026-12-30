"""Inference engineering on top of tiny_tf, one increment at a time.

    roofline / decode_vs_prefill   arithmetic intensity of prefill (compute-bound) vs decode (bandwidth-bound)
    BlockAllocator, PagedKVCache   PagedAttention (Kwon et al., SOSP 2023, arXiv 2309.06180): KV in fixed-size
                                   blocks + a block table, no fragmentation; refcounted blocks give prefix sharing
                                   (as in vLLM's prefix caching / SGLang's RadixAttention, arXiv 2312.07104)
    simulate_batching              static vs continuous ("iteration-level") batching (Orca, OSDI 2022)
    quantize_kv / dequantize_kv    per-token symmetric int8 KV (KIVI-style asymmetric schemes go further)
    speculative_step               speculative sampling with rejection (Leviathan et al. 2023, arXiv 2211.17192;
                                   Chen et al. 2023, arXiv 2302.01318): the output distribution equals the target's
    flash_attention                tiled attention with an online softmax (Dao et al. 2022, arXiv 2205.14135):
                                   never materialises the T×T matrix
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .cache import KVCache


# ---------------------------------------------------------------- E1. roofline
@dataclass(frozen=True)
class Hardware:
    name: str
    peak_flops: float     # FLOP/s
    bandwidth: float      # bytes/s

    @property
    def ridge(self) -> float:             # FLOP per byte where compute and memory time are equal
        return self.peak_flops / self.bandwidth


H100_SXM = Hardware("NVIDIA H100 SXM (bf16 dense)", 989e12, 3.35e12)


def matmul_intensity(tokens: int, d_in: int, d_out: int, bytes_per_weight: float = 2.0) -> float:
    """FLOPs per byte for multiplying `tokens` activations by a (d_in × d_out) weight that must be read once:
    2·tokens·d_in·d_out FLOPs over d_in·d_out·bytes weight bytes (+ small activation traffic)."""
    flops = 2 * tokens * d_in * d_out
    bytes_moved = d_in * d_out * bytes_per_weight + tokens * (d_in + d_out) * 2
    return flops / bytes_moved


def attainable(intensity: float, hw: Hardware = H100_SXM) -> float:
    return min(hw.peak_flops, intensity * hw.bandwidth)


# ---------------------------------------------------------------- E3/E4. paged KV with prefix sharing
class BlockAllocator:
    """A pool of fixed-size KV blocks shared by all sequences, with reference counts."""

    def __init__(self, n_blocks: int, block_size: int, n_kv: int, head_dim: int):
        self.block_size = block_size
        self.k = torch.zeros(n_blocks, n_kv, block_size, head_dim)
        self.v = torch.zeros(n_blocks, n_kv, block_size, head_dim)
        self.refcount = [0] * n_blocks
        self.free = list(range(n_blocks - 1, -1, -1))

    def allocate(self) -> int:
        if not self.free:
            raise MemoryError("KV block pool exhausted")
        b = self.free.pop()
        self.refcount[b] = 1
        return b

    def release(self, b: int) -> None:
        self.refcount[b] -= 1
        if self.refcount[b] == 0:
            self.free.append(b)

    def used(self) -> int:
        return len(self.refcount) - len(self.free)


class PagedKVCache(KVCache):
    """Same interface as KVCache (one layer, batch size 1) but stored in pool blocks via a block table."""

    def __init__(self, pool: BlockAllocator):
        super().__init__()
        self.pool, self.table, self.n = pool, [], 0

    def __len__(self):
        return self.n

    def next_position(self):
        return 0 if self.pos is None else int(self.pos[-1]) + 1

    def fork(self) -> "PagedKVCache":
        """Share every block of this sequence (e.g. a common system prompt): no copying, refcounts go up."""
        child = PagedKVCache(self.pool)
        child.table, child.n, child.pos = list(self.table), self.n, None if self.pos is None else self.pos.clone()
        for b in self.table:
            self.pool.refcount[b] += 1
        return child

    def _writable_last_block(self) -> int:
        b = self.table[-1]
        if self.pool.refcount[b] > 1:                     # copy-on-write: the partly filled block is shared
            nb = self.pool.allocate()
            self.pool.k[nb], self.pool.v[nb] = self.pool.k[b], self.pool.v[b]
            self.pool.release(b)
            self.table[-1] = nb
            b = nb
        return b

    def update(self, k, v, positions):                    # k, v: (1, n_kv, T, D)
        bs = self.pool.block_size
        for t in range(k.shape[2]):
            slot = self.n % bs
            if slot == 0:
                self.table.append(self.pool.allocate())
            b = self._writable_last_block()
            self.pool.k[b, :, slot], self.pool.v[b, :, slot] = k[0, :, t], v[0, :, t]
            self.n += 1
        self.pos = positions if self.pos is None else torch.cat([self.pos, positions])
        return self.gather() + (self.pos,)

    def gather(self):
        """Read the sequence's K, V back in order (a paged-attention kernel reads blocks in place instead)."""
        k = torch.cat([self.pool.k[b] for b in self.table], dim=1)[:, : self.n]
        v = torch.cat([self.pool.v[b] for b in self.table], dim=1)[:, : self.n]
        return k[None], v[None]

    def free(self):
        for b in self.table:
            self.pool.release(b)
        self.table, self.n, self.pos = [], 0, None


# ---------------------------------------------------------------- E5. batching
@dataclass
class Request:
    rid: int
    arrival: int          # step at which it arrives
    prompt: int           # prompt tokens (prefill)
    output: int           # tokens to generate
    done_at: int | None = None
    first_token_at: int | None = None
    generated: int = 0
    prefilled: bool = False


def simulate_batching(requests: list[Request], max_batch: int, continuous: bool, token_budget: int = 512,
                      steps_limit: int = 100_000) -> dict:
    """Step-level simulation. Each step costs 1 time unit if its token count ≤ token_budget (prefill of a prompt
    counts its prompt tokens; each decoding request counts 1). Static batching admits a new batch only when the whole
    previous batch has finished; continuous batching refills free slots every step."""
    reqs = [Request(r.rid, r.arrival, r.prompt, r.output) for r in requests]
    waiting, running, t = [], [], 0
    pending = sorted(reqs, key=lambda r: r.arrival)
    while (pending or waiting or running) and t < steps_limit:
        while pending and pending[0].arrival <= t:
            waiting.append(pending.pop(0))
        can_admit = continuous or not running
        if can_admit:
            while waiting and len(running) < max_batch:
                running.append(waiting.pop(0))
        tokens = 0
        for r in running:
            if not r.prefilled:
                if tokens + r.prompt > token_budget and tokens > 0:
                    continue
                tokens += r.prompt
                r.prefilled = True
                r.first_token_at = t + 1
                r.generated = 1
            else:
                tokens += 1
                r.generated += 1
            if r.generated >= r.output:
                r.done_at = t + 1
        running = [r for r in running if r.done_at is None]
        t += 1
    finished = [r for r in reqs if r.done_at is not None]
    lat = [r.done_at - r.arrival for r in finished]
    ttft = [r.first_token_at - r.arrival for r in finished]
    total_tokens = sum(r.output for r in finished)
    return {"steps": t, "throughput": total_tokens / max(1, t), "mean_latency": sum(lat) / max(1, len(lat)),
            "mean_ttft": sum(ttft) / max(1, len(ttft)), "finished": len(finished)}


# ---------------------------------------------------------------- E6. KV quantisation
def quantize_kv(x: torch.Tensor, bits: int = 8):
    """Symmetric per-token (last-dim) quantisation: x ≈ scale · q with q in [−(2^(b−1)−1), 2^(b−1)−1]."""
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.clamp(torch.round(x / scale), -qmax, qmax).to(torch.int8)
    return q, scale


def dequantize_kv(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale


# ---------------------------------------------------------------- E7. speculative decoding
def speculative_step(p_target: torch.Tensor, q_draft: torch.Tensor, draft_tokens: torch.Tensor,
                     p_extra: torch.Tensor, generator=None) -> list[int]:
    """One verification round. q_draft[i] is the draft distribution that produced draft_tokens[i]; p_target[i] is the
    target distribution at the same position; p_extra is the target's distribution after all drafts.

    Accept token x with probability min(1, p(x)/q(x)); at the first rejection sample from norm(max(0, p − q)) and stop;
    if all are accepted, sample one bonus token from p_extra. The accepted sequence is distributed exactly as if the
    target had sampled alone (Leviathan et al. 2023, Theorem 1)."""
    out = []
    for i, x in enumerate(draft_tokens.tolist()):
        p, q = p_target[i], q_draft[i]
        if torch.rand((), generator=generator) < torch.clamp(p[x] / q[x], max=1.0):
            out.append(x)
            continue
        residual = torch.clamp(p - q, min=0)
        out.append(int(torch.multinomial(residual / residual.sum(), 1, generator=generator)))
        return out
    out.append(int(torch.multinomial(p_extra, 1, generator=generator)))
    return out


def expected_tokens_per_round(alpha: float, gamma: int) -> float:
    """Expected tokens per target forward with acceptance rate α and γ drafts: (1 − α^(γ+1)) / (1 − α)."""
    return gamma + 1 if alpha >= 1 else (1 - alpha ** (gamma + 1)) / (1 - alpha)


# ---------------------------------------------------------------- E8. tiled attention with online softmax
def flash_attention(q, k, v, block: int = 16, causal: bool = True):
    """softmax(QKᵀ/√d)V computed block by block. For each query block keep a running max m, running denominator l and
    running output o; for each key block: m' = max(m, rowmax(S)), rescale o and l by exp(m − m'), add exp(S − m')·V."""
    B, H, T, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.empty_like(q)
    for qs in range(0, T, block):
        qb = q[:, :, qs:qs + block] * scale
        m = torch.full(qb.shape[:-1], float("-inf"))
        l = torch.zeros(qb.shape[:-1])
        o = torch.zeros_like(qb)
        q_idx = torch.arange(qs, min(qs + block, T))
        for ks in range(0, T, block):
            if causal and ks > q_idx[-1]:
                break                                       # every key in this block is in the future
            s = qb @ k[:, :, ks:ks + block].transpose(-2, -1)
            if causal:
                k_idx = torch.arange(ks, min(ks + block, T))
                s = s.masked_fill(k_idx[None, :] > q_idx[:, None], float("-inf"))
            m_new = torch.maximum(m, s.amax(-1))
            p = torch.exp(s - m_new[..., None])
            corr = torch.exp(m - m_new)
            l = l * corr + p.sum(-1)
            o = o * corr[..., None] + p @ v[:, :, ks:ks + block]
            m = m_new
        out[:, :, qs:qs + block] = o / l[..., None]
    return out


def attention_hbm_bytes(T: int, d: int, block: int, bytes_per: int = 2) -> dict:
    """Rough HBM traffic for one head: naive writes and reads the T×T score and probability matrices; tiled reads
    Q once and K, V once per query block."""
    naive = (3 * T * d + 4 * T * T + T * d) * bytes_per
    tiled = (T * d + 2 * T * d * math.ceil(T / block) + T * d) * bytes_per
    return {"naive": naive, "tiled": tiled}
