"""T2 (regime x representation) + F6 (correctness vs output tokens, per width) from ecc-rtl records.

Reads the JSONL emitted by ecc_train.rtlgen.run and writes:
  * results/rtlgen/T2.md            regime x representation verdict table
  * results/rtlgen/f6_token_wall.{pdf,png}   correctness vs output tokens, truncation wall marked

The load-bearing distinction (RQ5): TRUNCATED is plotted as its own outcome, never as correctness 0.
Run: python scripts/plot_f6.py results/rtlgen/rtl_dense.jsonl [more.jsonl ...]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVELS = ["L_cfg", "L_hmatrix", "L_param", "L_raw"]
LVL_COLOR = {"L_cfg": "#1f5fa8", "L_hmatrix": "#7a4fbf", "L_param": "#2a9d3a", "L_raw": "#b02020"}
F6_WIDTHS = [8, 32, 64, 128, 257, 512]


def model_label(m: str) -> str:
    if "A3B" in m:
        return "MoE-30B-A3B"
    if "32B" in m:
        return "dense-32B"
    return m.rstrip("/").split("/")[-1]


def load(paths: list[str]) -> list[dict]:
    recs: list[dict] = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                recs.append(json.loads(line))
    return recs


def _pct(rs: list[dict], verdict: str) -> float:
    return 100.0 * sum(1 for r in rs if r["verdict"] == verdict) / len(rs)


def t2_table(recs: list[dict]) -> str:
    by = defaultdict(list)
    for r in recs:
        by[(model_label(r["model"]), r["level"])].append(r)
    out = ["# T2 — regime x representation (RTL generation, L0-L2 scored)", ""]
    out.append("| model | repr | n | %pass | %trunc | %L1_fail | %malf | mean J | max✓ width |")
    out.append("|---|---|--:|--:|--:|--:|--:|--:|--:|")
    for (model, level) in sorted(by, key=lambda k: (k[0], LEVELS.index(k[1]))):
        rs = by[(model, level)]
        pass_widths = [r["bits"] for r in rs if r["verdict"] == "pass"]
        out.append(
            f"| {model} | {level} | {len(rs)} | {_pct(rs, 'pass'):.0f} | "
            f"{_pct(rs, 'truncated'):.0f} | {_pct(rs, 'L1_fail'):.0f} | "
            f"{_pct(rs, 'malformed'):.0f} | {sum(r['J'] for r in rs) / len(rs):.0f} | "
            f"{max(pass_widths) if pass_widths else '—'} |"
        )
    return "\n".join(out) + "\n"


def f6_figure(recs: list[dict], out_dir: Path) -> None:
    models = sorted({model_label(r["model"]) for r in recs})
    fig, axes = plt.subplots(1, len(models), figsize=(6.0 * len(models), 4.0), squeeze=False)
    cap = recs[0]["cap"]
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    for ax, model in zip(axes[0], models, strict=True):
        ax.axvline(cap, color="black", ls="--", lw=1.2)
        ax.text(cap * 1.03, 0.5, f"output budget\n{cap} tok", fontsize=7, va="center")
        ax.axvspan(cap, 10 ** 5.2, color="red", alpha=0.05)
        for level in LEVELS:
            pts = [r for r in recs if model_label(r["model"]) == model and r["level"] == level]
            by_w: dict[int, list[dict]] = defaultdict(list)
            for r in pts:
                by_w[r["bits"]].append(r)
            xs_ok, ys_ok, xs_tr, ys_tr = [], [], [], []
            for _w, rs in sorted(by_w.items()):
                x = sum(r["ref_tokens"] for r in rs) / len(rs)
                trunc = sum(1 for r in rs if r["verdict"] == "truncated") / len(rs)
                scored = [r for r in rs if r["verdict"] != "truncated"]
                if trunc >= 0.5:
                    xs_tr.append(x)
                    ys_tr.append(0.0)
                if scored:
                    xs_ok.append(x)
                    ys_ok.append(sum(1 for r in scored if r["verdict"] == "pass") / len(scored))
            c = LVL_COLOR[level]
            if xs_ok:
                # markers only: several widths share one x (L_cfg is width-independent length),
                # so a connecting line would render a spurious vertical streak
                ax.plot(xs_ok, ys_ok, "o", color=c, label=level, ms=8)
            if xs_tr:
                ax.scatter(xs_tr, ys_tr, marker="x", s=90, color=c, linewidths=2.2,
                           label=f"{level} truncated", zorder=5)
        ax.set_xscale("log")
        ax.set_xlabel("output tokens required (log)")
        ax.set_ylabel("L2 pass rate")
        ax.set_ylim(-0.08, 1.08)
        ax.set_title(f"F6 — {model}: correctness vs output length")
        ax.legend(fontsize=7, loc="center left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"f6_token_wall.{ext}", dpi=200, bbox_inches="tight")


def main() -> int:
    paths = sys.argv[1:]
    if not paths:
        print("usage: plot_f6.py records.jsonl [more.jsonl ...]")
        return 2
    recs = load(paths)
    out_dir = Path(__file__).resolve().parents[1] / "results" / "rtlgen"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "T2.md").write_text(t2_table(recs))
    f6_figure(recs, out_dir)
    print(t2_table(recs))
    print(f"wrote {out_dir}/T2.md and f6_token_wall.{{pdf,png}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
