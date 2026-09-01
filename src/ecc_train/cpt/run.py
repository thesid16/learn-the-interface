"""A5 — continued pretraining (CPT) on unlabelled RTL, then SFT. Tests "domain-adapt first". aicoe.

Stage 1 (CPT): plain causal-LM training on unlabelled Verilog — emitted by the oracle for free (no
labels used). Stage 2 (SFT): the normal LoRA fit on (NL -> config) pairs. The question is whether
seeing RTL first buys anything for emitting the config.

    ecc-cpt --model <dir|repo> [--cpt-steps 500] [--sft-steps 800] [--4bit] [--eval-cap 80]
"""

from __future__ import annotations

import argparse
import random

import torch

from ecc_data import splits
from ecc_data.representations import Level, emit
from ecc_gen.spec import ParamSpace

from ..scratch.data import build_pairs
from ..scratch.run import measure_energy
from ..sft.run import evaluate, load_model, train_lora


def _rtl_corpus(cfgs: list, space: ParamSpace, n: int) -> list[str]:
    """Unlabelled RTL for CPT: L_param + L_raw of sampled designs (the oracle is a free corpus)."""
    rng = random.Random(0)
    texts: list[str] = []
    for cfg in [rng.choice(cfgs) for _ in range(n)]:
        texts.append(emit(cfg, space, Level.L_PARAM if rng.random() < 0.5 else Level.L_RAW))
    return texts


def continued_pretrain(tok: object, model: object, texts: list[str], steps: int) -> object:
    """Stage 1 — causal LM on raw Verilog chunks (no prompt template, no labels)."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lcfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)  # type: ignore[attr-defined]
    seqs = [
        tok(t, return_tensors="pt", truncation=True, max_length=1024).input_ids[0]  # type: ignore[operator,attr-defined]
        for t in texts
    ]
    rng = random.Random(0)
    model.train()  # type: ignore[attr-defined]
    for step in range(steps):
        seq = rng.choice(seqs).unsqueeze(0).to(model.device)  # type: ignore[attr-defined]
        loss = model(seq, labels=seq).loss  # type: ignore[operator]
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 50 == 0:
            print(f"  cpt step {step} loss {loss.item():.4f}", flush=True)
    model.eval()  # type: ignore[attr-defined]
    return model


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ecc-cpt")
    ap.add_argument("--model", required=True)
    ap.add_argument("--cpt-steps", dest="cpt_steps", type=int, default=500)
    ap.add_argument("--sft-steps", dest="sft_steps", type=int, default=800)
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--corpus", type=int, default=2000, help="unlabelled RTL designs for CPT")
    ap.add_argument("--eval-cap", dest="eval_cap", type=int, default=80)
    ap.add_argument("--splits", default="val,test_id,test_ood_width")
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    args = ap.parse_args(argv)

    space = ParamSpace.load()
    protocol = splits.default_protocol(space)
    mats = splits.materialize_splits(protocol, space, train_limit=args.train)
    tok, model = load_model(args.model, load_4bit=args.four_bit)

    texts = _rtl_corpus(mats["train"], space, args.corpus)
    print(f"=== A5 CPT->SFT: {args.model} ({len(texts)} RTL designs) ===", flush=True)
    model, cj, cs = measure_energy(lambda: continued_pretrain(tok, model, texts, args.cpt_steps))
    print(f"CPT in {cs:.0f}s, {cj:.0f} J", flush=True)
    pairs = build_pairs(mats["train"], nl_per=1)
    model, sj, ss = measure_energy(lambda: train_lora(tok, model, pairs, args.sft_steps))
    print(f"SFT in {ss:.0f}s, {sj:.0f} J", flush=True)

    print("split n config_exact encoder_match legal J/design", flush=True)
    for name in args.splits.split(","):
        cfgs = mats.get(name, [])
        step = max(1, len(cfgs) // args.eval_cap)
        sample = cfgs[::step][: args.eval_cap]
        m, ej, _ = measure_energy(lambda s=sample: evaluate(tok, model, space, s))
        print(
            f"{name} {int(m['n'])} {m['config_exact']:.3f} "
            f"{m['encoder_match']:.3f} {m['legal']:.3f} {ej / max(1, len(sample)):.2f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
