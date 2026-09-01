"""The ``ecc-train`` CLI — the nn-copy memorization probe (pure-Python, no GPU).

nn-copy retrieves the single nearest train config and returns it. Real RAG (retrieve k, inject as
few-shot demonstrations, generate with the base model) is a separate GPU entrypoint, ``ecc-rag``.
"""

from __future__ import annotations

import argparse

from ecc_data import splits
from ecc_gen.spec import ParamSpace

from .evaluate import evaluate_nn_copy
from .rag import RagIndex


def _cmd_nn_copy(args: argparse.Namespace, space: ParamSpace) -> int:
    protocol = splits.default_protocol(space)
    mats = splits.materialize_splits(protocol, space, train_limit=args.train)  # train uncapped
    index = RagIndex(mats["train"])
    print(f"nn-copy  (train index = {len(index.train)} configs)")
    print(f"{'split':16}{'n':>6}{'config_exact':>14}{'encoder_match':>15}{'field_acc':>11}")
    for name in args.splits.split(","):
        cfgs = mats.get(name, [])
        step = max(1, len(cfgs) // args.cap)
        m = evaluate_nn_copy(index, cfgs[::step][: args.cap], name)
        print(
            f"{m.split:16}{m.n:>6}{m.config_exact:>14.3f}"
            f"{m.encoder_match:>15.3f}{m.field_accuracy:>11.3f}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    space = ParamSpace.load()
    parser = argparse.ArgumentParser(prog="ecc-train", description="ECC model tracks")
    sub = parser.add_subparsers(dest="cmd", required=True)
    nn = sub.add_parser("nn-copy", help="nearest-neighbour copy memorization probe (no GPU)")
    nn.add_argument("--train", type=int, default=5000)
    nn.add_argument("--cap", type=int, default=400, help="eval configs per split")
    nn.add_argument("--splits", default="val,test_id,test_ood_width,test_ood_combo")
    args = parser.parse_args(argv)
    if args.cmd == "nn-copy":
        return _cmd_nn_copy(args, space)
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
