"""The ``ecc-gen`` command-line tool (front door to the generator).

Subcommands: generate (config -> fileset), validate (legality), determinism (P1.7),
golden-diff (P1.8 — regression diff vs a committed reference snapshot of ecc-gen's output).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import determinism, golden
from .generate import IllegalConfigError, generate_files
from .spec.config import EccConfig, config_sha, validate
from .spec.param_space import ParamSpace


def _add_config_args(p: argparse.ArgumentParser, space: ParamSpace) -> None:
    p.add_argument("--words", type=int, required=True)
    p.add_argument("--bits", type=int, required=True)
    p.add_argument(
        "--mem-type", dest="mem_type", choices=space.enum_values("mem_type"), required=True
    )
    p.add_argument("--architecture", choices=space.enum_values("architecture"), default="basic")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--ecc-bypass", dest="ecc_bypass", action="store_true")
    p.add_argument("--executable", action="store_true")


def _config(args: argparse.Namespace) -> EccConfig:
    return EccConfig(
        words=args.words, bits=args.bits, mem_type=args.mem_type, debug=args.debug,
        diagnostic=args.diagnostic, architecture=args.architecture,
        ecc_bypass=args.ecc_bypass, executable=args.executable,
    )


def _cmd_generate(args: argparse.Namespace, space: ParamSpace) -> int:
    cfg = _config(args)
    try:
        files = generate_files(cfg, space)
    except IllegalConfigError as exc:
        print(f"refused (illegal config): {exc}", file=sys.stderr)
        return 1
    out = Path(args.out)
    for name, content in sorted(files.items()):
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)
    print(f"wrote {len(files)} files to {out}/  (config_sha {config_sha(cfg)[:12]})")
    return 0


def _cmd_validate(args: argparse.Namespace, space: ParamSpace) -> int:
    violations = validate(_config(args), space)
    if not violations:
        print("legal")
        return 0
    for v in violations:
        print(f"{v.rule_id}: {v.message}")
    return 1


def _cmd_determinism(args: argparse.Namespace, space: ParamSpace) -> int:
    configs = list(determinism.iter_product_configs(space))
    if args.sample:
        step = max(1, len(configs) // args.sample)
        configs = configs[::step][: args.sample]
    report = determinism.run(space, configs)
    print(
        f"determinism: {report.checked} configs, "
        f"{len(report.nondeterministic)} nondeterministic"
    )
    return 0 if report.ok else 1


def _cmd_golden_diff(args: argparse.Namespace, space: ParamSpace) -> int:
    golden_dir = Path(args.golden)
    if not golden_dir.is_dir():
        print(
            f"golden-diff: {golden_dir}/ not found — point --golden at a committed reference "
            "snapshot of ecc-gen's output (capture one with `generate`).",
            file=sys.stderr,
        )
        return 2
    report = golden.run(space, golden_dir, determinism.iter_product_configs(space))
    print(
        f"golden-diff: {report.matched}/{report.checked} byte-identical; "
        f"{len(report.missing_golden)} missing golden; {len(report.mismatches)} mismatches"
    )
    for m in report.mismatches[:20]:
        print(f"  MISMATCH {m.config_sha[:12]} {m.filename}: {m.reason}")
    return 0 if report.ok else 1


def main(argv: list[str] | None = None) -> int:
    space = ParamSpace.load()
    parser = argparse.ArgumentParser(prog="ecc-gen", description="ECC memory-wrapper generator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    gen = sub.add_parser("generate", help="emit the artifact fileset for a config")
    _add_config_args(gen, space)
    gen.add_argument("--out", required=True)

    val = sub.add_parser("validate", help="check a config against the legality rules")
    _add_config_args(val, space)

    det = sub.add_parser("determinism", help="assert configs regenerate byte-identical (P1.7)")
    det.add_argument("--sample", type=int, default=0, help="check N spread configs (0 = full grid)")

    gld = sub.add_parser("golden-diff", help="byte-diff the grid vs a reference snapshot (P1.8)")
    gld.add_argument("--golden", required=True)

    args = parser.parse_args(argv)
    dispatch = {
        "generate": _cmd_generate,
        "validate": _cmd_validate,
        "determinism": _cmd_determinism,
        "golden-diff": _cmd_golden_diff,
    }
    return dispatch[args.cmd](args, space)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
