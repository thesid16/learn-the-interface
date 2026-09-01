"""A0 zero-shot + A3 LoRA SFT for an instruct coder model (Track A). Runs on aicoe.

    ecc-sft --model <dir|repo> [--lora] [--steps N] [--train N] [--eval-cap N] [--splits a,b]

A0 (no --lora): prompt the base model to emit the config. A3 (--lora): LoRA-SFT on the
(NL -> config) pairs first. Metrics match the from-scratch/RAG rows for direct comparison.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch

from ecc_data import splits
from ecc_gen.spec import EccConfig, ParamSpace, is_legal

from ..rag import FIELDS
from ..scratch.data import build_pairs, parse_config
from ..scratch.run import measure_energy

SYS = (
    "Convert the memory spec into a JSON object with EXACTLY these keys and nothing else: "
    "architecture (basic|bw_wait), bits (int), debug (bool), diagnostic (bool), "
    "ecc_bypass (bool), executable (bool), mem_type (SP|DP|DPREG), words (int). "
    "Output only the JSON."
)


def _prompt(tok: object, nl: str) -> str:
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": nl}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)  # type: ignore[attr-defined]


def _extract_json(text: str) -> str:
    i, j = text.find("{"), text.rfind("}")
    return text[i : j + 1] if 0 <= i < j else text


def _lenient_config(text: str) -> object:
    """Tolerant parse: ignore extra keys, coerce types. Gives a zero-shot model a fair shot."""
    import json

    from ecc_gen.spec import EccConfig

    try:
        d = json.loads(_extract_json(text))
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    kw: dict = {}
    for f in FIELDS:
        if f not in d:
            return None
        v = d[f]
        try:
            if f in ("words", "bits"):
                kw[f] = int(v)
            elif f in ("mem_type", "architecture"):
                kw[f] = str(v)
            else:
                kw[f] = v if isinstance(v, bool) else str(v).strip().lower() in ("true", "yes", "1")
        except Exception:
            return None
    try:
        return EccConfig(**kw)
    except Exception:
        return None


def load_model(model_id: str, load_4bit: bool = False) -> tuple[object, object]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Single GPU: multi-GPU device_map="auto" produces garbage/NaN generations on this
    # Blackwell (sm_120) + torch 2.11 stack (verified). eager attention is the safe kernel.
    kwargs: dict = {"device_map": {"": 0}, "attn_implementation": "eager"}
    if load_4bit:
        # QLoRA: ~18GB for a 32B — fits when the GPU is shared. Also the plan's A3 approach.
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tok, model


@torch.no_grad()
def evaluate(tok: object, model: object, space: ParamSpace, configs: Sequence[EccConfig]) -> dict:
    exact = enc = legal = 0
    for i, cfg in enumerate(configs):
        nl = build_pairs([cfg], nl_per=1)[0][0]
        ids = tok(_prompt(tok, nl), return_tensors="pt").to(model.device)  # type: ignore[operator,attr-defined]
        out = model.generate(  # type: ignore[attr-defined]
            **ids, max_new_tokens=100, do_sample=False, pad_token_id=tok.pad_token_id  # type: ignore[attr-defined]
        )
        gen = tok.decode(out[0][ids.input_ids.shape[1] :], skip_special_tokens=True)  # type: ignore[attr-defined]
        pred = parse_config(_extract_json(gen), space) or _lenient_config(gen)
        if i < 2:
            print(f"    [dbg] bits={cfg.bits} gen={gen[:80]!r} ok={pred is not None}", flush=True)
        if pred is None:
            continue
        if all(getattr(pred, f) == getattr(cfg, f) for f in FIELDS):
            exact += 1
        if pred.bits == cfg.bits:
            enc += 1
        legal += int(is_legal(pred, space))
    n = max(1, len(configs))
    return {
        "n": float(len(configs)),
        "config_exact": exact / n,
        "encoder_match": enc / n,
        "legal": legal / n,
    }


def train_lora(tok: object, model: object, pairs: Sequence[tuple[str, str]], steps: int) -> object:
    import random

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    # gradient checkpointing keeps activation memory bounded — essential for a 30B MoE whose
    # experts all compute in the backward (OOMs 96GB otherwise). generate() still works with
    # use_cache off (just slower), so no re-enable dance is needed.
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()  # type: ignore[attr-defined]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)  # type: ignore[attr-defined]
    seqs = [
        tok(_prompt(tok, nl) + tgt + tok.eos_token, return_tensors="pt").input_ids[0]  # type: ignore[operator,attr-defined]
        for nl, tgt in pairs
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
            print(f"  lora step {step} loss {loss.item():.4f}", flush=True)
    model.eval()  # type: ignore[attr-defined]
    return model


def train_full(tok: object, model: object, pairs: Sequence[tuple[str, str]], steps: int) -> object:
    """A4 — full-parameter SFT (no adapter). A small base (1.5B/3B) in bf16; every weight trains.
    Isolates PEFT-vs-full from model size. Grad checkpointing keeps activations bounded."""
    import random

    model.gradient_checkpointing_enable()  # type: ignore[attr-defined]
    opt = torch.optim.AdamW(  # type: ignore[attr-defined]
        model.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01  # type: ignore[attr-defined]
    )
    seqs = [
        tok(_prompt(tok, nl) + tgt + tok.eos_token, return_tensors="pt").input_ids[0]  # type: ignore[operator,attr-defined]
        for nl, tgt in pairs
    ]
    rng = random.Random(0)
    model.train()  # type: ignore[attr-defined]
    for step in range(steps):
        seq = rng.choice(seqs).unsqueeze(0).to(model.device)  # type: ignore[attr-defined]
        loss = model(seq, labels=seq).loss  # type: ignore[operator]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # type: ignore[attr-defined]
        opt.step()
        opt.zero_grad()
        if step % 50 == 0:
            print(f"  full step {step} loss {loss.item():.4f}", flush=True)
    model.eval()  # type: ignore[attr-defined]
    return model


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ecc-sft")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", action="store_true", help="A3 LoRA SFT (else A0 zero-shot)")
    ap.add_argument("--full", action="store_true", help="A4 full-parameter SFT (bf16 small base)")
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--eval-cap", type=int, default=80)
    ap.add_argument("--splits", default="val,test_id,test_ood_width")
    ap.add_argument(
        "--4bit", dest="four_bit", action="store_true", help="QLoRA: load base in 4-bit"
    )
    args = ap.parse_args(argv)

    space = ParamSpace.load()
    protocol = splits.default_protocol(space)
    mats = splits.materialize_splits(protocol, space, train_limit=args.train)
    tok, model = load_model(args.model, load_4bit=args.four_bit)

    tag = "A0 zero-shot"
    if args.full:
        tag = "A4 full-SFT"
        pairs = build_pairs(mats["train"], nl_per=1)
        model, tj, ts = measure_energy(lambda: train_full(tok, model, pairs, args.steps))
        print(f"full-SFT trained in {ts:.0f}s, {tj:.0f} J", flush=True)
    elif args.lora:
        tag = "A3 LoRA"
        pairs = build_pairs(mats["train"], nl_per=1)
        model, tj, ts = measure_energy(lambda: train_lora(tok, model, pairs, args.steps))
        print(f"LoRA trained in {ts:.0f}s, {tj:.0f} J", flush=True)

    print(f"=== {tag}: {args.model} ===", flush=True)
    print("split n config_exact encoder_match legal J/design", flush=True)
    for name in args.splits.split(","):
        cfgs = mats.get(name, [])
        step = max(1, len(cfgs) // args.eval_cap)
        sample = cfgs[::step][: args.eval_cap]
        m, ej, _ = measure_energy(lambda s=sample: evaluate(tok, model, space, s))
        j_per = ej / max(1, len(sample))
        print(
            f"{name} {int(m['n'])} {m['config_exact']:.3f} "
            f"{m['encoder_match']:.3f} {m['legal']:.3f} {j_per:.2f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
