"""Grammar-constrained decoding over the config schema (B3). Runs on aicoe.

Fills the 8 slots left-to-right under per-field constraints, so every decode is a
structurally-valid config (valid enums, valid bools, integer widths): int slots greedily
emit masked digit tokens; enum/bool slots pick the highest-scoring valid value. Correctness
then rests only on whether the model copied the two integers right.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as F

from ecc_gen.spec import ParamSpace

from .model import Seq2Seq
from .serialize import field_order
from .tok import Vocab


@torch.no_grad()
def _end_logits(model: Seq2Seq, mem: torch.Tensor, pad: torch.Tensor, ids: list[int], dev: str):
    return model.decode(torch.tensor([ids], device=dev), mem, pad)[0, -1]


@torch.no_grad()
def _seq_logprob(
    model: Seq2Seq, mem: torch.Tensor, pad: torch.Tensor,
    prefix: list[int], cand: list[int], dev: str,
) -> float:
    logp = F.log_softmax(model.decode(torch.tensor([prefix + cand], device=dev), mem, pad)[0], -1)
    return sum(float(logp[len(prefix) - 1 + j, tid]) for j, tid in enumerate(cand))


@torch.no_grad()
def _decode_int(
    model: Seq2Seq, vocab: Vocab, mem: torch.Tensor, pad: torch.Tensor,
    prefix: list[int], dev: str, max_tok: int = 6,
) -> tuple[str, list[int]]:
    digits = torch.tensor(vocab.digit_ids, device=dev)
    slot: list[int] = []
    for _ in range(max_tok):
        logits = _end_logits(model, mem, pad, prefix + slot, dev)
        masked = torch.full_like(logits, float("-inf"))
        masked[digits] = logits[digits]
        if slot:
            masked[vocab.sep] = logits[vocab.sep]  # sep only after >=1 digit
        nxt = int(masked.argmax())
        if nxt == vocab.sep:
            break
        slot.append(nxt)
    return (vocab.token_text(slot) or "0"), prefix + slot


@torch.no_grad()
def _decode_choice(
    model: Seq2Seq, vocab: Vocab, mem: torch.Tensor, pad: torch.Tensor,
    prefix: list[int], candidates: Sequence[str], dev: str,
) -> tuple[str, list[int]]:
    best, best_ids, best_score = candidates[0], vocab.value_ids(candidates[0]), float("-inf")
    for cand in candidates:
        cand_ids = vocab.value_ids(cand)
        score = _seq_logprob(model, mem, pad, prefix, cand_ids, dev)
        if score > best_score:
            best, best_ids, best_score = cand, cand_ids, score
    return best, prefix + best_ids


@torch.no_grad()
def free_decode(
    model: Seq2Seq, vocab: Vocab, space: ParamSpace, src_ids: list[int], dev: str, max_len: int = 48
) -> list[str]:
    """B3 ablation — greedy UNCONSTRAINED decode (grammar OFF). Free-runs the decoder to EOS, then
    splits the tokens on [SEP] into slots. May emit the wrong slot count or invalid enums/ints —
    what constrained_decode prevents; deserialize() then rejects the malformed ones."""
    src = torch.tensor([src_ids], device=dev)
    pad = torch.zeros(1, len(src_ids), dtype=torch.bool, device=dev)
    mem = model.encode(src, pad)
    ids = [vocab.bos]
    for _ in range(max_len):
        nxt = int(_end_logits(model, mem, pad, ids, dev).argmax())
        if nxt == vocab.eos:
            break
        ids.append(nxt)
    slots: list[str] = []
    cur: list[int] = []
    for t in ids[1:]:
        if t == vocab.sep:
            slots.append(vocab.token_text(cur))
            cur = []
        else:
            cur.append(t)
    slots.append(vocab.token_text(cur))
    return slots


@torch.no_grad()
def constrained_decode(
    model: Seq2Seq, vocab: Vocab, space: ParamSpace, src_ids: list[int], dev: str
) -> list[str]:
    src = torch.tensor([src_ids], device=dev)
    pad = torch.zeros(1, len(src_ids), dtype=torch.bool, device=dev)
    mem = model.encode(src, pad)
    prefix, values = [vocab.bos], []
    order = field_order(space)
    for i, field in enumerate(order):
        kind = space.param_type(field)
        if kind == "int":
            val, prefix = _decode_int(model, vocab, mem, pad, prefix, dev)
        else:
            cands = space.enum_values(field) if kind == "enum" else ["0", "1"]
            val, prefix = _decode_choice(model, vocab, mem, pad, prefix, cands, dev)
        values.append(val)
        if i < len(order) - 1:
            prefix.append(vocab.sep)
    return values
