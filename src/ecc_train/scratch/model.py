"""A compact char-level GPT trained from scratch (Track B). Runs on the aicoe GPUs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

# Reserved token ids (chars \x00..\x03 never appear in printable NL/JSON).
PAD, UNK, SEP, END = 0, 1, 2, 3
_SPECIAL = ["\x00", "\x01", "\x02", "\x03"]


class CharVocab:
    """Fixed printable-ASCII char vocabulary + 4 specials — no OOV, fully deterministic."""

    def __init__(self) -> None:
        chars = [chr(i) for i in range(32, 127)] + ["\n", "\t"]
        self.itos = _SPECIAL + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, s: str) -> list[int]:
        return [self.stoi.get(c, UNK) for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids if 0 <= i < len(self.itos) and i > END)


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256


class Block(nn.Module):
    def __init__(self, c: GPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(c.n_embd)
        self.qkv = nn.Linear(c.n_embd, 3 * c.n_embd)
        self.proj = nn.Linear(c.n_embd, c.n_embd)
        self.ln2 = nn.LayerNorm(c.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(c.n_embd, 4 * c.n_embd), nn.GELU(), nn.Linear(4 * c.n_embd, c.n_embd)
        )
        self.n_head = c.n_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(dim, dim=2)
        head = self.n_head

        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(bsz, seqlen, head, dim // head).transpose(1, 2)

        y = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), is_causal=True)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(bsz, seqlen, dim))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, c: GPTConfig) -> None:
        super().__init__()
        self.cfg = c
        self.tok = nn.Embedding(c.vocab_size, c.n_embd)
        self.pos = nn.Embedding(c.block_size, c.n_embd)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(idx.size(1), device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None, :, :]
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new: int, end_id: int = END) -> torch.Tensor:
        for _ in range(max_new):
            logits = self(idx[:, -self.cfg.block_size :])
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, nxt], dim=1)
            if bool((nxt == end_id).all()):
                break
        return idx

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
