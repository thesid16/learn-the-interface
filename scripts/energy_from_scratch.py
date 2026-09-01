"""Option-B energy for the from-scratch DSL model, GPU1-ISOLATED (complements energy_gpu1.py).

Trains the 10M lifted seq2seq (grammar-constrained) then measures inference energy (config
generation) on physical GPU1 via the per-GPU NVML energy counter, idle-subtracted, n>=3.

    CUDA_VISIBLE_DEVICES=1 python scripts/energy_from_scratch.py --n 80 --repeats 3 --idle 120
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ecc_data import splits
from ecc_energy.rig import idle_baseline, repeat_measure
from ecc_gen.spec import ParamSpace
from ecc_train.scratch2.data import build_pairs, corpus_texts
from ecc_train.scratch2.decode import constrained_decode
from ecc_train.scratch2.model import SIZES, S2SConfig, Seq2Seq
from ecc_train.scratch2.run import evaluate, train
from ecc_train.scratch2.tok import Vocab, train_bpe

GPU = 1  # physical GPU1 (NVML index); model on cuda:0 via CUDA_VISIBLE_DEVICES=1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="10M")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--train-n", dest="train_n", type=int, default=10000)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--idle", type=float, default=120.0)
    ap.add_argument("--out", default="results/energy_b")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    space = ParamSpace.load()
    proto = splits.default_protocol(space)
    mats = splits.materialize_splits(proto, space, train_limit=args.train_n)
    pairs = build_pairs(mats["train"], space, nl_per=4)
    vocab = Vocab(train_bpe(corpus_texts(mats["train"], space, nl_per=4), 1500))
    d_model, n_head, el, dl = SIZES[args.size]
    model = Seq2Seq(
        S2SConfig(vocab.size, d_model=d_model, n_head=n_head, enc_layers=el, dec_layers=dl)
    ).to(dev)
    print(f"[{time.strftime('%H:%M:%S')}] train from-scratch {args.size} "
          f"({model.num_params() / 1e6:.1f}M, {len(pairs)} pairs)...", flush=True)
    train(model, pairs, vocab, dev, args.steps, 64)
    model.eval()

    val = mats["val"]
    specs = val[:: max(1, len(val) // args.n)][: args.n]
    ce = evaluate(model, vocab, space, specs, dev, True)["config_exact"]  # pass rate for J/correct

    src = [vocab.src_ids(build_pairs([c], space, nl_per=1)[0][0]) for c in specs]

    @torch.no_grad()
    def gen() -> None:
        for s in src:
            constrained_decode(model, vocab, space, s, dev)

    with torch.no_grad():  # warmup (excluded from measurement)
        for s in src[:3]:
            constrained_decode(model, vocab, space, s, dev)

    print(f"[{time.strftime('%H:%M:%S')}] idle baseline {args.idle}s on GPU{GPU}...", flush=True)
    idle = idle_baseline(seconds=args.idle, gpu_index=GPU)
    print(f"  idle: gpu_j={idle.gpu_j} over {idle.wall_s:.0f}s", flush=True)
    _, s = repeat_measure(gen, repeats=args.repeats, gpu_index=GPU, idle=idle)
    n = len(specs)
    jd = s["j_mean"] / n
    jc = jd / ce if ce > 0 else float("inf")
    rec = {
        "model": "from_scratch_10M", "n_designs": n, "repeats": args.repeats,
        "gpu": "physical GPU1 (NVML idx 1)", "exclusive": "gpu1_isolated", "clocks_pinned": False,
        "pass_rate": round(ce, 3), "j_per_design": round(jd, 3), "j_per_correct": round(jc, 3),
        "j_run_mean": round(s["j_mean"], 2), "j_run_std": round(s["j_std"], 2),
        "wall_s_mean": round(s["wall_s_mean"], 3),
    }
    print(f"  RESULT {json.dumps(rec)}", flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "from_scratch_10M.json").write_text(json.dumps(rec, indent=2))
    print(f"[{time.strftime('%H:%M:%S')}] DONE from-scratch energy", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
