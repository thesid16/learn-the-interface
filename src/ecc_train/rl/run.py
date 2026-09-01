"""A6 — verifier-guided RL via rejection-sampling fine-tuning (STaR / RFT). Runs on aicoe.

The oracle (ecc-bench + is_legal) is a perfect, free reward — almost no RTL-LLM work has that. Each
round: sample K configs per spec at temperature, keep only the verifier-correct ones (legal AND
byte-correct), LoRA-SFT on those winners, repeat. No human labels beyond the spec — the verifier
supplies ground truth, so the model bootstraps toward configs that pass, not ones that look right.

    ecc-rl --model <dir|repo> [--rounds 3] [--k 6] [--temp 0.8] [--4bit] [--eval-cap 80]

Reward here is config-exactness (the L_cfg design is byte-correct iff the config is right). For the
RTL rows the same loop uses L2/L3 pass as the reward — the plumbing (`ecc_bench`) is identical.
"""

from __future__ import annotations

import argparse

import torch

from ecc_data import splits
from ecc_gen.spec import EccConfig, ParamSpace, is_legal

from ..rag import FIELDS
from ..scratch.data import build_pairs, parse_config
from ..scratch.run import measure_energy
from ..sft.run import _extract_json, _lenient_config, _prompt, evaluate, load_model, train_lora


@torch.no_grad()
def _sample_configs(tok: object, model: object, nl: str, k: int, temp: float, space: ParamSpace):
    """K sampled candidate configs for one spec (temperature sampling → diversity to filter)."""
    ids = tok(_prompt(tok, nl), return_tensors="pt").to(model.device)  # type: ignore[operator,attr-defined]
    out = model.generate(  # type: ignore[attr-defined]
        **ids, max_new_tokens=100, do_sample=True, temperature=temp, num_return_sequences=k,
        pad_token_id=tok.pad_token_id,  # type: ignore[attr-defined]
    )
    cands: list[EccConfig] = []
    for row in out:
        gen = tok.decode(row[ids.input_ids.shape[1] :], skip_special_tokens=True)  # type: ignore[attr-defined]
        pred = parse_config(_extract_json(gen), space) or _lenient_config(gen)
        if pred is not None:
            cands.append(pred)
    return cands


def _reward(pred: EccConfig, target: EccConfig, space: ParamSpace) -> float:
    """Verifier reward: illegal → 0; half for a right-width encoder, full for a byte-correct design.
    The oracle checks legality; the spec's own target checks exactness."""
    if not is_legal(pred, space):
        return 0.0
    if all(getattr(pred, f) == getattr(target, f) for f in FIELDS):
        return 1.0
    return 0.5 if pred.bits == target.bits else 0.1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ecc-rl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--pool", type=int, default=256, help="specs sampled per round")
    ap.add_argument("--steps", type=int, default=200, help="SFT steps per round on the winners")
    ap.add_argument("--eval-cap", dest="eval_cap", type=int, default=80)
    ap.add_argument("--splits", default="val,test_id,test_ood_width")
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    args = ap.parse_args(argv)

    space = ParamSpace.load()
    protocol = splits.default_protocol(space)
    mats = splits.materialize_splits(protocol, space, train_limit=args.train)
    tok, model = load_model(args.model, load_4bit=args.four_bit)
    train_cfgs = mats["train"]
    print(f"=== A6 verifier-RL: {args.model} rounds={args.rounds} k={args.k} ===", flush=True)

    def one_round(rnd: int) -> object:
        nonlocal model
        rng = __import__("random").Random(rnd)
        pool = [rng.choice(train_cfgs) for _ in range(args.pool)]
        winners: list[tuple[str, str]] = []
        rewards: list[float] = []
        for cfg in pool:
            nl = build_pairs([cfg], nl_per=1)[0][0]
            best, best_r = None, 0.0
            for pred in _sample_configs(tok, model, nl, args.k, args.temp, space):
                r = _reward(pred, cfg, space)
                if r > best_r:
                    best, best_r = pred, r
            rewards.append(best_r)
            if best is not None and best_r >= 1.0:  # keep only verifier-correct samples
                winners.append((nl, build_pairs([best], nl_per=1)[0][1]))
        acc = sum(1 for r in rewards if r >= 1.0) / max(1, len(rewards))
        print(f"  round {rnd}: mean_reward={sum(rewards)/max(1,len(rewards)):.3f} "
              f"solved={acc:.3f} winners={len(winners)}", flush=True)
        if winners:
            model = train_lora(tok, model, winners, args.steps)
        return model

    _, tj, ts = measure_energy(lambda: [one_round(r) for r in range(args.rounds)])
    print(f"RL trained in {ts:.0f}s, {tj:.0f} J", flush=True)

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
