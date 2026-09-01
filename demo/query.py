"""CLI: query a from-scratch model and watch spec -> config -> verified RTL.

    python -m demo.query --list
    python -m demo.query --model scratch2_10M --spec "32-bit single-port SECDED, 128 words deep"
    python -m demo.query --model scratch2_10M --spec "..." --show-rtl
    python -m demo.query --model scratch2_10M --spec "..." --no-grammar   # ablation

No GPU, no network — the model runs on this laptop's CPU.
"""

from __future__ import annotations

import argparse
import json
import sys

from .infer_local import get_local_model
from .pipeline import config_dict, expand_and_verify
from .registry import find, local_models


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="demo.query")
    ap.add_argument("--list", action="store_true", help="list the imported from-scratch models")
    ap.add_argument("--model", default="scratch2_10M")
    ap.add_argument("--spec", help="natural-language memory spec")
    ap.add_argument("--no-grammar", dest="no_grammar", action="store_true",
                    help="ablation: unconstrained decode (may emit an invalid config)")
    ap.add_argument("--show-rtl", dest="show_rtl", action="store_true")
    args = ap.parse_args(argv)

    models = local_models()
    if args.list or not args.spec:
        if not models:
            print("No local models found under demo/models/. Run the import step first.")
            return 0
        print("Imported from-scratch models (run live on this CPU):")
        for e in models:
            m = (e.get("meta") or {}).get("metrics", {}).get("test_id", {})
            acc = m.get("config_exact", e["measured"].get("acc"))
            acc_s = f"{acc:.3f}" if isinstance(acc, (int, float)) else "?"
            print(f"  {e['id']:16} {e['params_m']:>6.1f}M params   test_id config-exact {acc_s}")
        if not args.spec:
            print("\nGive --spec \"...\" to query one.")
        return 0

    entry = find(args.model)
    if entry is None or entry.get("kind") != "local":
        print(f"'{args.model}' is not an imported local model. Try --list.", file=sys.stderr)
        return 2

    lm = get_local_model(entry["artifact"])
    res = lm.infer(args.spec, grammar=not args.no_grammar)
    cfg = res["config"]

    print(f"\n  spec    {args.spec}")
    print(f"  model   {args.model}  ({entry['params_m']}M params · {res['latency_ms']} ms · "
          f"{res['n_src_tokens']} input tokens · grammar {'on' if not args.no_grammar else 'OFF'})")
    print(f"  slots   {res['raw_values']}")
    if cfg is None:
        print("  => model produced a structurally-INVALID config (deserialize failed)")
        return 1
    print(f"  config  {json.dumps(config_dict(cfg))}")

    out = expand_and_verify(cfg)
    if out.get("refused"):
        print(f"  => REFUSED — {out['reason']}")
        return 1
    v = out["verdict"]
    if v.get("skipped"):
        print(f"  => GENERATED  ({out['data_bits']} data + {out['check_bits']} check bits) — "
              f"live verification skipped for this large design")
        return 0
    badge = "VERIFIED [OK]" if v["passed"] else "FAILED [X]"
    print(f"  => {badge}  ({out['data_bits']} data + {out['check_bits']} check bits, Hsiao SECDED)")
    for lr in v["levels"]:
        print(f"       {lr['level']:16} {'pass' if lr['passed'] else 'FAIL':4}  {lr['detail']}")
    if args.show_rtl:
        print("\n----- encoder.v -----\n" + out["encoder"])
        print("\n----- decoder.v -----\n" + out["decoder"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
