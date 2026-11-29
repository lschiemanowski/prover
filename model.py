"""A minimal decoder-only Transformer that can load the prover models (lschiemanowski/prover).

Architecture (must match the checkpoint exactly, parameter names included):
  token embedding -> N x [RMSNorm -> attention -> residual, RMSNorm -> SwiGLU MLP -> residual]
  -> final RMSNorm -> linear head (weights tied to the embedding)

Attention uses grouped-query attention (fewer key/value heads than query heads),
RMSNorm on queries and keys ("QK-norm") and rotary position embeddings (RoPE).

Generation deliberately has no KV cache: every new token re-runs the whole sequence.
That is slower but keeps the code obvious.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 16_384
    d_model: int = 1024
    n_layers: int = 18
    n_heads: int = 16
    n_kv_heads: int = 4
    d_ff: int = 2816
    max_seq_len: int = 4096
    rope_theta: float = 100_000.0
    norm_eps: float = 1e-6
    qk_norm: bool = True
    tie_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def rope_tables(head_dim: int, seq_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape (seq_len, head_dim / 2)."""
    freqs = 1.0 / theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(seq_len).float(), freqs)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (x[i], x[i + d/2]) by a position-dependent angle. x: (B, H, T, D)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        hd = cfg.head_dim
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * hd, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.wo = nn.Linear(cfg.n_heads * hd, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(hd, cfg.norm_eps)
        self.k_norm = RMSNorm(hd, cfg.norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        hd = self.cfg.head_dim
        q = self.wq(x).view(B, T, self.cfg.n_heads, hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.cfg.n_kv_heads, hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.cfg.n_kv_heads, hd).transpose(1, 2)
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        # enable_gqa: each key/value head is shared by n_heads / n_kv_heads query heads.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return self.wo(y.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        return x + self.mlp(self.mlp_norm(x))


class Transformer(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied embeddings
        cos, sin = rope_tables(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, T) token ids -> logits for the *last* position only: (B, vocab)."""
        T = ids.shape[1]
        cos, sin = self.cos[:T], self.sin[:T]
        x = self.tok_emb(ids)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.lm_head(self.final_norm(x[:, -1]))


def load_model(path: Path, device: torch.device) -> Transformer:
    """Load a model folder (config.json + model.safetensors), as on Hugging Face."""
    cfg = json.loads((path / "config.json").read_text())
    state = safetensors.torch.load_file(path / "model.safetensors")
    # The file leaves out the output head, since it is the embedding matrix again.
    state["lm_head.weight"] = state["tok_emb.weight"]
    model = Transformer(Config(**cfg))
    model.load_state_dict(state)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return model.to(device=device, dtype=dtype).eval()


@torch.no_grad()
def sample(
    model: Transformer,
    prompt_ids: list[int],
    n: int,
    stop_ids: set[int],
    max_new_tokens: int = 64,
    temperature: float = 1.0,
) -> list[tuple[list[int], float]]:
    """Draw `n` independent continuations of the prompt.

    Each continuation ends just before the first stop token (or after `max_new_tokens`,
    which we treat as a failure and drop). Returns (token_ids, log_prob) pairs, where
    log_prob is the model's (untempered) log-probability of the continuation *including*
    the stop token, i.e. how confident the model is in "this tactic, then end of tactic".
    """
    device = next(model.parameters()).device
    stops = torch.tensor(sorted(stop_ids), device=device)
    seqs = torch.tensor([prompt_ids] * n, device=device)
    logp = torch.zeros(n, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    for _ in range(max_new_tokens):
        logits = model(seqs).float()
        tok = torch.multinomial((logits / temperature).softmax(-1), 1).squeeze(1)
        tok_logp = logits.log_softmax(-1).gather(1, tok[:, None]).squeeze(1)
        # Rows that already stopped keep generating; we just ignore those tokens.
        logp += torch.where(done, 0.0, tok_logp)
        done |= torch.isin(tok, stops)
        seqs = torch.cat([seqs, tok[:, None]], dim=1)
        if done.all():
            break

    results = []
    for i in range(n):
        if not done[i]:
            continue  # ran out of tokens without finishing the tactic
        gen = seqs[i, len(prompt_ids):].tolist()
        stop_at = next(j for j, t in enumerate(gen) if t in stop_ids)
        results.append((gen[:stop_at], logp[i].item()))
    return results
