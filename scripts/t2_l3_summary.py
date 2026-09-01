"""Summarise the Step-2 L3 re-score into T2 cells (L2 vs L3, truncation held distinct).

Reads the JSONL records emitted by `ecc-rtl --l3` and prints, per (regime x representation)
cell: n, the verdict breakdown, and the L2 and L3 pass rates. For the LoRA-SFT L_hmatrix cell
it aggregates the 5 seeds (per-seed L3 array + mean +/- std). Output doubles as ready-to-paste
RESULTS.lock entries.

    python scripts/t2_l3_summary.py results/rtlgen_l3
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def _load(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def _rates(recs: list[dict]) -> dict:
    n = len(recs)
    vc = Counter(r["verdict"] for r in recs)
    # L2 pass = behaves as SECDED (old T2). verdict pass|L3_fail both have L2==True.
    l2 = sum(1 for r in recs if r.get("L2") is True)
    # L3 pass = formally equivalent to the reference (verdict == pass, with --l3 on).
    l3 = sum(1 for r in recs if r.get("verdict") == "pass")
    trunc = vc.get("truncated", 0)
    return {
        "n": n, "verdicts": dict(vc),
        "L2_pass": l2, "L2_rate": round(l2 / n, 3) if n else None,
        "L3_pass": l3, "L3_rate": round(l3 / n, 3) if n else None,
        "truncated": trunc,
    }


def main(argv: list[str]) -> int:
    d = Path(argv[0]) if argv else Path("results/rtlgen_l3")
    print(f"=== T2 L3 re-score summary from {d} ===\n")

    # --- few-shot dense: L_raw / L_param / L_hmatrix ---
    fs = d / "rtl_dense_fewshot_l3.jsonl"
    if fs.exists():
        recs = _load(fs)
        print(f"# few-shot dense-32B (4-bit)  [{fs.name}, {len(recs)} recs]")
        for level in ("L_raw", "L_param", "L_hmatrix"):
            lv = [r for r in recs if r["level"] == level]
            if lv:
                s = _rates(lv)
                print(f"  T2.few_shot.{level:9} n={s['n']:2}  L2={s['L2_rate']}  "
                      f"L3={s['L3_rate']}  trunc={s['truncated']}  {s['verdicts']}")
        print()

    # --- LoRA-SFT L_hmatrix, 5 seeds (bf16) ---
    seed_files = sorted(d.glob("rtl_hmatrix_sft_seed*_l3.jsonl"))
    if seed_files:
        print(f"# LoRA-SFT L_hmatrix bf16, {len(seed_files)} seeds")
        l3_arr, l2_arr = [], []
        for sf in seed_files:
            recs = _load(sf)
            s = _rates(recs)
            l3_arr.append(s["L3_rate"])
            l2_arr.append(s["L2_rate"])
            seed = sf.stem.split("seed")[1].split("_")[0]
            print(f"  seed {seed}: n={s['n']:2}  L2={s['L2_rate']}  L3={s['L3_rate']}  "
                  f"trunc={s['truncated']}  {s['verdicts']}")
        if l3_arr:
            m3 = statistics.mean(l3_arr)
            sd3 = statistics.stdev(l3_arr) if len(l3_arr) > 1 else 0.0
            m2 = statistics.mean(l2_arr)
            print(f"\n  T2.lora_sft.L_hmatrix  L3 mean={m3:.3f} +/- {sd3:.3f}  (per-seed {l3_arr})")
            print(f"  (L2 mean={m2:.3f} for comparison; few-shot L_hmatrix baseline = 0.17)")
            print(f"  clears 0.17 baseline by >1 std? {'YES' if m3 - sd3 > 0.17 else 'NO'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
