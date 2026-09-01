"""Train + evaluate the lifted seq2seq DSL model; report J/correct-design + energy. aicoe.

    ecc-dsl2 --size {10M,50M,125M,350M} [--steps N] [--train-n N] [--eval-cap N] [--splits ...]

Config-aware BPE (B2) + seq2seq (B4) + grammar-constrained decoding (B3). J/correct-design =
J/design / config_exact — the unit that actually matters, reported for every point.
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Sequence

import torch
from torch.nn import functional as F

from ecc_data import splits
from ecc_gen.spec import EccConfig, ParamSpace, is_legal

from ..rag import FIELDS
from ..scratch.run import measure_energy
from .data import build_pairs, corpus_texts
from .decode import constrained_decode, free_decode
from .model import SIZES, S2SConfig, Seq2Seq
from .serialize import deserialize
from .tok import Vocab, train_bpe


def _batch(pairs, vocab: Vocab, dev: str, bs: int, rng: random.Random, max_len: int):
    sample = [rng.choice(pairs) for _ in range(bs)]
    src = [vocab.src_ids(nl)[:max_len] for nl, _ in sample]
    tgt = [vocab.tgt_ids(vals)[:max_len] for _, vals in sample]
    sm, tm = max(len(s) for s in src), max(len(t) for t in tgt)
    src_t = torch.full((bs, sm), vocab.pad, dtype=torch.long)
    tgt_t = torch.full((bs, tm), vocab.pad, dtype=torch.long)
    for i, (s, t) in enumerate(zip(src, tgt, strict=True)):
        src_t[i, : len(s)] = torch.tensor(s)
        tgt_t[i, : len(t)] = torch.tensor(t)
    return src_t.to(dev), (src_t == vocab.pad).to(dev), tgt_t.to(dev)


def train(
    model: Seq2Seq, pairs, vocab: Vocab, dev: str, steps: int, bs: int, lr: float = 3e-4
) -> None:
    import math

    warmup = min(300, max(1, steps // 12))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    rng = random.Random(0)
    model.train()
    for step in range(steps):
        # linear warmup -> cosine decay: without it the 50M+ models diverge (loss climbs back up)
        if step < warmup:
            cur = lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur = lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = cur
        src, src_pad, tgt = _batch(pairs, vocab, dev, bs, rng, model.cfg.max_len)
        logits = model(src, src_pad, tgt[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=vocab.pad
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # the other half of the fix
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            print(f"  step {step:>5} loss {loss.item():.4f} lr {cur:.2e}", flush=True)
    model.eval()


def evaluate(
    model: Seq2Seq, vocab: Vocab, space: ParamSpace, configs: Sequence[EccConfig], dev: str,
    grammar: bool = True,
) -> dict[str, float]:
    exact = enc = legal = 0
    decode = constrained_decode if grammar else free_decode  # B3 ablation toggle
    for cfg in configs:
        nl = build_pairs([cfg], space, nl_per=1)[0][0]
        pred = deserialize(decode(model, vocab, space, vocab.src_ids(nl), dev), space)
        if pred is None:
            continue
        if all(getattr(pred, f) == getattr(cfg, f) for f in FIELDS):
            exact += 1
        if pred.bits == cfg.bits:
            enc += 1
        legal += int(is_legal(pred, space))
    n = max(1, len(configs))
    return {"config_exact": exact / n, "encoder_match": enc / n, "legal": legal / n}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ecc-dsl2")
    ap.add_argument("--size", choices=list(SIZES), default="10M")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--train-n", dest="train_n", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--nl-per", dest="nl_per", type=int, default=4)
    ap.add_argument("--eval-cap", dest="eval_cap", type=int, default=120)
    ap.add_argument("--vocab", type=int, default=1500)
    ap.add_argument("--splits", default="val,test_id,test_ood_width")
    ap.add_argument("--no-grammar", dest="no_grammar", action="store_true",
                    help="B3 ablation: unconstrained (free) decode instead of grammar-constrained")
    args = ap.parse_args(argv)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    space = ParamSpace.load()
    protocol = splits.default_protocol(space)
    mats = splits.materialize_splits(protocol, space, train_limit=args.train_n)
    pairs = build_pairs(mats["train"], space, nl_per=args.nl_per)
    vocab = Vocab(train_bpe(corpus_texts(mats["train"], space, nl_per=args.nl_per), args.vocab))
    print(f"size={args.size} pairs={len(pairs)} vocab={vocab.size} device={dev}", flush=True)

    d_model, n_head, enc_l, dec_l = SIZES[args.size]
    model = Seq2Seq(
        S2SConfig(vocab.size, d_model=d_model, n_head=n_head, enc_layers=enc_l, dec_layers=dec_l)
    ).to(dev)
    print(f"params={model.num_params() / 1e6:.1f}M", flush=True)

    _, tj, ts = measure_energy(lambda: train(model, pairs, vocab, dev, args.steps, args.batch))
    print(f"TRAIN {args.size} {ts:.0f}s {tj:.0f}J {tj / 3.6e6:.2e}kWh", flush=True)

    print(
        f"{'split':15}{'cfg_exact':>10}{'enc_match':>10}{'legal':>7}"
        f"{'J/design':>10}{'J/correct':>11}",
        flush=True,
    )
    for name in args.splits.split(","):
        cfgs = mats.get(name, [])
        sample = cfgs[:: max(1, len(cfgs) // args.eval_cap)][: args.eval_cap]
        m, ej, _ = measure_energy(
            lambda s=sample: evaluate(model, vocab, space, s, dev, not args.no_grammar)
        )
        jd = ej / max(1, len(sample))
        jc = jd / m["config_exact"] if m["config_exact"] > 0 else float("inf")
        print(
            f"{name:15}{m['config_exact']:>10.3f}{m['encoder_match']:>10.3f}"
            f"{m['legal']:>7.3f}{jd:>10.2f}{jc:>11.1f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
