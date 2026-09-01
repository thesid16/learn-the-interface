"""Train + evaluate + energy-account the from-scratch DSL model (B5). Runs on aicoe.

Usage:  ecc-scratch [--train N] [--steps N] [--batch N] [--eval-cap N] [--splits a,b,c]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Sequence
from typing import TypeVar

import torch
from torch.nn import functional as F

from ecc_data import splits
from ecc_gen.spec import EccConfig, ParamSpace

from ..rag import FIELDS
from .data import build_pairs, parse_config, target_text
from .model import END, GPT, PAD, SEP, CharVocab, GPTConfig

T = TypeVar("T")


def _encode(vocab: CharVocab, prompt: str, target: str, block: int) -> list[int]:
    return [*vocab.encode(prompt), SEP, *vocab.encode(target), END][:block]


def measure_energy(fn: Callable[[], T]) -> tuple[T, float, float]:
    """Run fn; return (result, GPU joules, wall seconds) via the NVML energy counter."""
    import pynvml

    pynvml.nvmlInit()
    handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]

    def total_mj() -> int:
        return sum(pynvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in handles)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start, t0 = total_mj(), time.time()
    result = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return result, (total_mj() - start) / 1000.0, time.time() - t0


def train(
    pairs: Sequence[tuple[str, str]], vocab: CharVocab, cfg: GPTConfig,
    device: str, steps: int, batch_size: int, lr: float = 3e-4,
) -> GPT:
    import random

    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    data = [_encode(vocab, p, t, cfg.block_size) for p, t in pairs]
    rng = random.Random(0)
    model.train()
    for step in range(steps):
        batch = [rng.choice(data) for _ in range(batch_size)]
        x = torch.full((batch_size, cfg.block_size), PAD, dtype=torch.long)
        for i, seq in enumerate(batch):
            x[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        x = x.to(device)
        logits = model(x[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), ignore_index=PAD
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == steps - 1:
            print(f"  step {step:>5}  loss {loss.item():.4f}", flush=True)
    return model


def evaluate(
    model: GPT, vocab: CharVocab, space: ParamSpace, configs: Sequence[EccConfig], device: str
) -> dict[str, float]:
    from ecc_gen.spec import is_legal

    model.eval()
    exact = enc = legal = 0
    field_acc = 0.0
    for i, cfg in enumerate(configs):
        prompt = [*vocab.encode(build_pairs([cfg], nl_per=1)[0][0]), SEP]
        idx = torch.tensor([prompt[-model.cfg.block_size :]], dtype=torch.long, device=device)
        out = model.generate(idx, max_new=200)[0].tolist()[len(prompt):]
        text = vocab.decode(out)
        pred = parse_config(text, space)
        if i < 2:
            print(f"    [dbg] want={target_text(cfg)[:48]} got={text[:70]!r}", flush=True)
        if pred is None:
            continue
        if all(getattr(pred, f) == getattr(cfg, f) for f in FIELDS):
            exact += 1
        if pred.bits == cfg.bits:
            enc += 1
        legal += int(is_legal(pred, space))
        field_acc += sum(1 for f in FIELDS if getattr(pred, f) == getattr(cfg, f)) / len(FIELDS)
    n = max(1, len(configs))
    return {
        "n": float(len(configs)),
        "config_exact": exact / n,
        "encoder_match": enc / n,
        "legal": legal / n,
        "field_acc": field_acc / n,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ecc-scratch", description="from-scratch DSL model (B5)")
    ap.add_argument("--train", type=int, default=8000)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eval-cap", type=int, default=300)
    ap.add_argument("--splits", default="val,test_id,test_ood_width,test_ood_combo")
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=8)
    ap.add_argument("--n-embd", type=int, default=256)
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    space = ParamSpace.load()
    protocol = splits.default_protocol(space)
    mats = splits.materialize_splits(protocol, space, train_limit=args.train)
    pairs = build_pairs(mats["train"], nl_per=2)
    vocab = CharVocab()
    cfg = GPTConfig(
        vocab_size=len(vocab), n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd
    )

    print(f"device={device}  train_pairs={len(pairs)}  block={cfg.block_size}", flush=True)
    print(f"sample target: {target_text(mats['train'][0])}", flush=True)
    model, train_j, train_s = measure_energy(
        lambda: train(pairs, vocab, cfg, device, args.steps, args.batch)
    )
    print(
        f"\ntrained {model.num_params() / 1e6:.2f}M params in {train_s:.0f}s, "
        f"{train_j:.0f} J ({train_j / 3.6e6:.2e} kWh)\n",
        flush=True,
    )

    print("split  n  config_exact  encoder_match  legal  J/design", flush=True)
    for name in args.splits.split(","):
        cfgs = mats.get(name, [])
        step = max(1, len(cfgs) // args.eval_cap)
        sample = cfgs[::step][: args.eval_cap]
        metrics, ej, _ = measure_energy(lambda s=sample: evaluate(model, vocab, space, s, device))
        j_per = ej / max(1, len(sample))
        print(
            f"{name} {int(metrics['n'])} {metrics['config_exact']:.3f} "
            f"{metrics['encoder_match']:.3f} {metrics['legal']:.3f} {j_per:.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
