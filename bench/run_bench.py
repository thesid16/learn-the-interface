"""ecc-bench runner — score candidate SECDED Verilog against the oracle contract (L0-L4).

Given a data width, generates the reference encoder/decoder with ecc-gen, then runs a
candidate through L0 lint (verilator), L1 elaborate + L2 fault-injection (iverilog/vvp), L3
formal equivalence vs the reference (yosys), L4 area delta. With no candidate it scores the
reference itself (a self-test: the harness must pass ecc-gen's own output).

    python run_bench.py --bits 64 [--candidate enc.v,dec.v]

Uses the repo's `ecc_gen` + `ecc_bench` packages (in ../src) and, per level, verilator /
iverilog+vvp / yosys.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))

from ecc_bench.formal import formal_equiv, synth_area  # noqa: E402
from ecc_bench.verify import verify_secded_rtl  # noqa: E402
from ecc_gen.codes import hmatrix_for_bits  # noqa: E402
from ecc_gen.rtl import decoder_module, encoder_module, render_decoder, render_encoder  # noqa: E402
from ecc_gen.spec import ParamSpace  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ecc-bench")
    ap.add_argument("--bits", type=int, required=True)
    ap.add_argument("--candidate", help="enc.v,dec.v paths; default = score the reference itself")
    args = ap.parse_args(argv)

    space = ParamSpace.load()
    h = hmatrix_for_bits(args.bits, space)
    gold_enc = render_encoder(h, encoder_module(args.bits))
    gold_dec = render_decoder(h, decoder_module(args.bits))
    if args.candidate:
        ep, dp = args.candidate.split(",")
        cand_enc, cand_dec = Path(ep).read_text(), Path(dp).read_text()
    else:
        cand_enc, cand_dec = gold_enc, gold_dec

    verd = verify_secded_rtl(cand_enc, cand_dec, h)
    print(f"=== ecc-bench, bits={args.bits} ===")
    for lr in verd.levels:
        print(f"  {lr.level:14} {'PASS' if lr.passed else 'FAIL'}  {lr.detail[:60]}")
    l3 = formal_equiv(cand_enc, gold_enc, encoder_module(args.bits))
    l4 = synth_area(cand_enc, gold_enc, encoder_module(args.bits))
    for lr in (l3, l4):
        print(f"  {lr.level:14} {'PASS' if lr.passed else 'FAIL'}  {lr.detail[:60]}")
    return 0 if verd.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
