"""A2b — real RAG: retrieve k nearest train configs, inject them as few-shot demonstrations, and
generate with the base model. Contrast with nn-copy (``ecc-train nn-copy``), which just returns the
nearest config verbatim. No training; the base model is prompted in-context. Runs on aicoe (GPU).

    ecc-rag --model <dir|repo> [--k 3] [--4bit] [--eval-cap N] [--train N] [--splits a,b]

Metrics (config_exact, encoder_match, legal, J/design, J/correct) match the from-scratch, nn-copy,
and SFT rows so the whole T2 table is directly comparable.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch

from ecc_data import splits
from ecc_gen.spec import EccConfig, ParamSpace, is_legal

from ..rag import FIELDS, RagIndex
from ..scratch.data import build_pairs, parse_config
from ..scratch.run import measure_energy
from ..sft.run import SYS, _extract_json, _lenient_config, load_model
from .demos import build_demos


def _fewshot_prompt(tok: object, index: RagIndex, query_nl: str, query: EccConfig, k: int) -> str:
    """system + k (user demo NL -> assistant JSON) turns + the query NL. Nearest demo sits last,
    adjacent to the query, where in-context models weight it most."""
    msgs: list[dict[str, str]] = [{"role": "system", "content": SYS}]
    for d_nl, d_json in reversed(build_demos(index, query, k)):
        msgs.append({"role": "user", "content": d_nl})
        msgs.append({"role": "assistant", "content": d_json})
    msgs.append({"role": "user", "content": query_nl})
    return tok.apply_chat_template(  # type: ignore[attr-defined,no-any-return]
        msgs, tokenize=False, add_generation_prompt=True
    )


@torch.no_grad()
def evaluate_rag(
    tok: object,
    model: object,
    space: ParamSpace,
    index: RagIndex,
    configs: Sequence[EccConfig],
    k: int,
) -> dict:
    exact = enc = legal = 0
    for i, cfg in enumerate(configs):
        nl = build_pairs([cfg], nl_per=1)[0][0]
        ids = tok(  # type: ignore[operator]
            _fewshot_prompt(tok, index, nl, cfg, k), return_tensors="pt"
        ).to(model.device)  # type: ignore[attr-defined]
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ecc-rag")
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, default=3, help="demonstrations retrieved per query")
    ap.add_argument("--train", type=int, default=5000)
    ap.add_argument("--eval-cap", dest="eval_cap", type=int, default=80)
    ap.add_argument("--splits", default="val,test_id,test_ood_width")
    ap.add_argument("--4bit", dest="four_bit", action="store_true", help="load base in 4-bit")
    args = ap.parse_args(argv)

    space = ParamSpace.load()
    protocol = splits.default_protocol(space)
    mats = splits.materialize_splits(protocol, space, train_limit=args.train)
    index = RagIndex(mats["train"])
    tok, model = load_model(args.model, load_4bit=args.four_bit)
    print(f"=== RAG k={args.k}: {args.model}  (index {len(index.train)}) ===", flush=True)
    print(
        f"{'split':16}{'config_exact':>13}{'enc_match':>11}{'legal':>7}"
        f"{'J/design':>10}{'J/correct':>11}",
        flush=True,
    )
    for name in args.splits.split(","):
        cfgs = mats.get(name, [])
        step = max(1, len(cfgs) // args.eval_cap)
        sample = cfgs[::step][: args.eval_cap]
        m, ej, _ = measure_energy(
            lambda s=sample: evaluate_rag(tok, model, space, index, s, args.k)
        )
        jd = ej / max(1, len(sample))
        jc = jd / m["config_exact"] if m["config_exact"] > 0 else float("inf")
        print(
            f"{name:16}{m['config_exact']:>13.3f}{m['encoder_match']:>11.3f}"
            f"{m['legal']:>7.3f}{jd:>10.2f}{jc:>11.1f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
