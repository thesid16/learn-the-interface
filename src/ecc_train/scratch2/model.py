"""From-scratch seq2seq (encoder-decoder) for NL -> config (B4). Runs on aicoe.

The decoder's cross-attention over the encoded NL is the copy mechanism the char-level
decoder-only model lacked — it reads the width straight out of the spec.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

# name -> (d_model, n_head, enc_layers, dec_layers) — the scaling sweep.
SIZES: dict[str, tuple[int, int, int, int]] = {
    "10M": (256, 4, 5, 5),
    "50M": (512, 8, 6, 6),
    "125M": (768, 12, 7, 7),
    "350M": (1024, 16, 12, 12),
}


@dataclass
class S2SConfig:
    vocab_size: int
    d_model: int = 256
    n_head: int = 4
    enc_layers: int = 5
    dec_layers: int = 5
    max_len: int = 96


class MHA(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.h, self.d = h, d
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def forward(
        self, x: torch.Tensor, ctx: torch.Tensor, *, causal: bool = False,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, tq, d = x.shape
        tk = ctx.shape[1]

        def sh(t: torch.Tensor, tt: int) -> torch.Tensor:
            return t.view(b, tt, self.h, d // self.h).transpose(1, 2)

        q, k, v = sh(self.q(x), tq), sh(self.k(ctx), tk), sh(self.v(ctx), tk)
        attn_mask = None
        if pad_mask is not None:  # (b, tk) True = padding
            neg = torch.zeros(b, 1, 1, tk, dtype=q.dtype, device=q.device)
            attn_mask = neg.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=causal)
        return self.o(y.transpose(1, 2).contiguous().view(b, tq, d))


class _FF(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncLayer(nn.Module):
    def __init__(self, c: S2SConfig) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.attn, self.ff = MHA(c.d_model, c.n_head), _FF(c.d_model)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.attn(h, h, causal=False, pad_mask=pad)
        return x + self.ff(self.ln2(x))


class DecLayer(nn.Module):
    def __init__(self, c: S2SConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d_model)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.ln3 = nn.LayerNorm(c.d_model)
        self.self_attn = MHA(c.d_model, c.n_head)
        self.cross_attn = MHA(c.d_model, c.n_head)
        self.ff = _FF(c.d_model)

    def forward(self, x: torch.Tensor, mem: torch.Tensor, src_pad: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.self_attn(h, h, causal=True)
        x = x + self.cross_attn(self.ln2(x), mem, causal=False, pad_mask=src_pad)
        return x + self.ff(self.ln3(x))


class Seq2Seq(nn.Module):
    def __init__(self, c: S2SConfig) -> None:
        super().__init__()
        self.cfg = c
        self.emb = nn.Embedding(c.vocab_size, c.d_model)
        self.pos = nn.Embedding(c.max_len, c.d_model)
        self.enc = nn.ModuleList([EncLayer(c) for _ in range(c.enc_layers)])
        self.dec = nn.ModuleList([DecLayer(c) for _ in range(c.dec_layers)])
        self.ln = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.head.weight = self.emb.weight  # tie after init (shares the emb's 0.02 init)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(ids.size(1), device=ids.device)
        return self.emb(ids) + self.pos(pos)[None, :, :]

    def encode(self, src: torch.Tensor, src_pad: torch.Tensor) -> torch.Tensor:
        x = self._embed(src)
        for layer in self.enc:
            x = layer(x, src_pad)
        return x

    def decode(self, tgt: torch.Tensor, mem: torch.Tensor, src_pad: torch.Tensor) -> torch.Tensor:
        x = self._embed(tgt)
        for layer in self.dec:
            x = layer(x, mem, src_pad)
        return self.head(self.ln(x))

    def forward(self, src: torch.Tensor, src_pad: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        return self.decode(tgt, self.encode(src, src_pad), src_pad)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
