"""The ``ecc-data`` command-line tool (the data engine's front door).

Subcommands: splits (freeze/verify splits.lock), build (materialise a corpus), leakage
(the RQ4 audit), tokens (representation length table, feeds T1/RQ5).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ecc_gen.spec import ParamSpace, config_sha

from . import leakage, splits
from .corpus import build_corpus
from .representations import Level, emit
from .tokenizer_study import representation_token_counts

DEFAULT_LOCK = Path("configs/splits.lock")


def _cmd_splits(args: argparse.Namespace, space: ParamSpace) -> int:
    lock = Path(args.lock)
    if args.verify:
        problems = splits.verify(splits.load(lock), space)
        if problems:
            for p in problems:
                print(f"MISMATCH {p}")
            return 1
        print(f"splits.lock verified: {lock}")
        return 0
    lock.parent.mkdir(parents=True, exist_ok=True)
    frozen = splits.freeze(splits.default_protocol(space), space, lock)
    sizes = ", ".join(f"{name}={len(shas)}" for name, shas in sorted(frozen.fixed_shas.items()))
    print(f"froze {lock}  ({sizes}; train=spec)")
    return 0


def _cmd_build(args: argparse.Namespace, space: ParamSpace) -> int:
    protocol = splits.default_protocol(space)
    split_configs = splits.materialize_splits(
        protocol, space, train_limit=args.train, per_split_cap=args.cap
    )
    stats = build_corpus(
        space, split_configs, Path(args.out),
        nl_n=args.nl, repair_per_split=args.repair, underspec_per_split=args.underspec,
    )
    total = sum(stats.counts.values())
    print(f"built corpus at {args.out}/  ({total} rows across {len(stats.counts)} files)")
    for name, count in sorted(stats.counts.items()):
        print(f"  {name}: {count}")
    return 0


def _cmd_leakage(args: argparse.Namespace, space: ParamSpace) -> int:
    protocol = splits.default_protocol(space)
    materialized = splits.materialize_splits(
        protocol, space, train_limit=args.train, per_split_cap=args.cap
    )
    train = materialized.pop("train")
    train_shas = {config_sha(c) for c in train}
    train_texts = [emit(c, space, Level.L_RAW) for c in train]
    test_shas = {name: {config_sha(c) for c in cfgs} for name, cfgs in materialized.items()}
    test_texts = {
        name: [emit(c, space, Level.L_RAW) for c in cfgs] for name, cfgs in materialized.items()
    }
    results = leakage.audit(
        train_shas, train_texts, test_shas, test_texts, threshold=args.threshold
    )
    print(f"leakage audit (train={len(train)}, threshold={args.threshold}):")
    print(f"{'split':16} {'cfg-overlap':>12} {'near-dup':>10}")
    ok = True
    for r in results:
        print(f"{r.split:16} {r.config_hash_overlap:>12} {r.near_dup_rate:>10.3f}")
        if r.config_hash_overlap:
            ok = False
    print("config-hash intersection with train is empty" if ok else "LEAKAGE: config overlap!")
    return 0 if ok else 1


def _cmd_tokens(args: argparse.Namespace, space: ParamSpace) -> int:
    from ecc_gen.spec import EccConfig

    print(f"{'bits':>5}  {'L_cfg':>7} {'L_hmatrix':>10} {'L_param':>9} {'L_raw':>9}")
    for bits in space.product_grid("bits"):
        cfg = EccConfig(
            words=1024, bits=bits, mem_type="SP", debug=False, diagnostic=False,
            architecture="basic", ecc_bypass=False, executable=False,
        )
        counts = representation_token_counts(cfg, space)
        print(
            f"{bits:>5}  {counts['L_cfg']:>7} {counts['L_hmatrix']:>10} "
            f"{counts['L_param']:>9} {counts['L_raw']:>9}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    space = ParamSpace.load()
    parser = argparse.ArgumentParser(prog="ecc-data", description="ECC data engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("splits", help="freeze or verify splits.lock (P2.8)")
    sp.add_argument("--lock", default=str(DEFAULT_LOCK))
    sp.add_argument("--verify", action="store_true", help="verify instead of freeze")

    bl = sub.add_parser("build", help="materialise a corpus (P2.2)")
    bl.add_argument("--out", required=True)
    bl.add_argument("--train", type=int, default=2000, help="train configs (dev cap)")
    bl.add_argument("--cap", type=int, default=None, help="cap every split at N (dev)")
    bl.add_argument("--nl", type=int, default=2)
    bl.add_argument("--repair", type=int, default=0)
    bl.add_argument("--underspec", type=int, default=0)

    lk = sub.add_parser("leakage", help="config-hash + MinHash near-dup audit (RQ4)")
    lk.add_argument("--train", type=int, default=1000)
    lk.add_argument("--cap", type=int, default=300)
    lk.add_argument("--threshold", type=float, default=0.8)

    sub.add_parser("tokens", help="representation length table (T1 / RQ5)")

    args = parser.parse_args(argv)
    dispatch = {
        "splits": _cmd_splits,
        "build": _cmd_build,
        "leakage": _cmd_leakage,
        "tokens": _cmd_tokens,
    }
    return dispatch[args.cmd](args, space)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
