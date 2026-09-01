"""Train a scratch2 seq2seq DSL model and export a self-contained, inspectable artifact.

    python -m ecc_train.scratch2.export --size 10M --steps 6000 --out demo_models/scratch2_10M

Writes an artifact directory the demo loads on CPU (no aicoe needed at inference time):
    weights.pt        fp16 state_dict (halved for transfer; upcast to fp32 on CPU load)
    tokenizer.json    the exact config-aware BPE (so digit/special ids match the weights)
    model_meta.json   architecture + training config + measured metrics (machine-readable)
    MODEL_CARD.md     the same, human-readable

run.py trains in memory and never persists; this is the persist+package step.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ecc_data import splits
from ecc_gen.spec import ParamSpace

from .data import build_pairs, corpus_texts
from .model import SIZES, S2SConfig, Seq2Seq
from .run import evaluate, train
from .tok import Vocab, train_bpe

_CARD = """# {name}

A **from-scratch** sequence-to-sequence model that reads a natural-language memory
spec and emits the eight-field ECC configuration; a deterministic generator
(`ecc-gen`) then expands that config into verified SECDED RTL. This is the
"learn the interface, not the implementation" model, trained from random init on
templated (spec, config) pairs — **no pre-trained weights**.

## Architecture
- Type: {arch}
- Parameters: **{num_params_m}M** ({num_params:,})
- d_model {d_model} · heads {n_head} · encoder layers {enc_layers} · decoder layers {dec_layers}
- max sequence length {max_len}
- Precision on disk: {dtype} (upcast to float32 for CPU inference)

## Tokenizer
- {tokenizer}
- vocab size **{vocab_size}**; special ids PAD/BOS/EOS/SEP = {pad}/{bos}/{eos}/{sep}
- The int slots (data width, depth) are decoded over the digit-token subset only.

## Decoding
- {decoding}: the 8 config slots are filled left-to-right under per-field
  constraints (int / enum / bool), so **every decode is a structurally-valid config**.
  Correctness then rests only on whether the two integers were copied right.

## Training
- {train_steps} steps · train {train_n} · batch {train_batch} · {train_nlper} NL/config
- device {train_device} · wall-clock {train_seconds}s
- width-disjoint splits (frozen `splits.lock`); test widths never seen in training.

## Measured accuracy (config-exact / encoder-match / legal)
| split | config-exact | encoder-match | legal |
|---|--:|--:|--:|
{metrics_rows}

- `val`, `test_id` are in-distribution deployment widths; `test_ood_width` is
  held-out widths (the honest generalization number).

## Query it
```
python -m demo.query --model {name} --spec "32-bit single-port SECDED, 128 words deep"
```
or open the demo UI (`make demo`) and pick this model.
"""


def _card(meta: dict) -> str:
    rows = "\n".join(
        f"| {s} | {m['config_exact']:.3f} | {m['encoder_match']:.3f} | {m['legal']:.3f} |"
        for s, m in meta["metrics"].items()
    )
    t = meta["train"]
    return _CARD.format(
        name=meta["name"], arch=meta["arch"], num_params_m=meta["num_params_m"],
        num_params=meta["num_params"], d_model=meta["d_model"], n_head=meta["n_head"],
        enc_layers=meta["enc_layers"], dec_layers=meta["dec_layers"], max_len=meta["max_len"],
        dtype=meta["dtype"], tokenizer=meta["tokenizer"], vocab_size=meta["vocab_size"],
        pad=meta["specials"]["pad"], bos=meta["specials"]["bos"], eos=meta["specials"]["eos"],
        sep=meta["specials"]["sep"], decoding=meta["decoding"], train_steps=t["steps"],
        train_n=t["train_n"], train_batch=t["batch"], train_nlper=t["nl_per"],
        train_device=t["device"], train_seconds=t["seconds"], metrics_rows=rows,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ecc-scratch2-export")
    ap.add_argument("--size", choices=list(SIZES), default="10M")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--train-n", dest="train_n", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--nl-per", dest="nl_per", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=1500)
    ap.add_argument("--eval-cap", dest="eval_cap", type=int, default=120)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    space = ParamSpace.load()
    protocol = splits.default_protocol(space)
    mats = splits.materialize_splits(protocol, space, train_limit=args.train_n)
    pairs = build_pairs(mats["train"], space, nl_per=args.nl_per)
    tok = train_bpe(corpus_texts(mats["train"], space, nl_per=args.nl_per), args.vocab)
    vocab = Vocab(tok)

    d_model, n_head, enc_l, dec_l = SIZES[args.size]
    model = Seq2Seq(
        S2SConfig(vocab.size, d_model=d_model, n_head=n_head, enc_layers=enc_l, dec_layers=dec_l)
    ).to(dev)
    n_params = model.num_params()
    print(f"size={args.size} params={n_params / 1e6:.1f}M vocab={vocab.size} dev={dev}", flush=True)

    t0 = time.time()
    train(model, pairs, vocab, dev, args.steps, args.batch)
    train_s = round(time.time() - t0, 1)

    metrics: dict[str, dict[str, float]] = {}
    for name in ("val", "test_id", "test_ood_width"):
        cfgs = mats.get(name, [])
        sample = cfgs[:: max(1, len(cfgs) // args.eval_cap)][: args.eval_cap]
        metrics[name] = evaluate(model, vocab, space, sample, dev, grammar=True)
        print(f"  eval {name}: {metrics[name]}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, out / "weights.pt")
    tok.save(str(out / "tokenizer.json"))
    meta = {
        "name": f"scratch2_{args.size}",
        "size": args.size,
        "arch": "seq2seq encoder-decoder transformer (from-scratch, random init)",
        "d_model": d_model, "n_head": n_head, "enc_layers": enc_l, "dec_layers": dec_l,
        "max_len": model.cfg.max_len, "vocab_size": vocab.size,
        "num_params": n_params, "num_params_m": round(n_params / 1e6, 2),
        "dtype": "float16",
        "tokenizer": f"config-aware BPE (Whitespace pre-tokenizer), vocab {args.vocab}",
        "decoding": "grammar-constrained slot decoding",
        "field_order": list(space.field_order),
        "train": {
            "steps": args.steps, "train_n": args.train_n, "batch": args.batch,
            "nl_per": args.nl_per, "seconds": train_s, "device": dev,
        },
        "metrics": metrics,
        "specials": {"pad": vocab.pad, "bos": vocab.bos, "eos": vocab.eos, "sep": vocab.sep},
    }
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2))
    (out / "MODEL_CARD.md").write_text(_card(meta))
    print(f"EXPORTED {out} ({n_params / 1e6:.1f}M, {train_s}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
