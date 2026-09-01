"""F3 — the money figure: accuracy vs energy Pareto — and the master T2 (regime x representation).

Unifies every measured row in the project onto one accuracy-energy plane (x = J/design log,
y = correctness, colour = representation, bubble = params) and emits the consolidated T2. Points are
the committed results (`docs/rq5_scratch2_scaling.md`, `retrieval_rows.md`, `rtlgen_results.md`, the
QLoRA baseline). L_hmatrix and the A4/A5/A6 regimes are not yet run — they are the open T2 cells.

Run: python scripts/plot_f3.py  ->  results/pareto/f3_pareto.{pdf,png} + docs/T2_master.md
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class Point:
    label: str
    regime: str
    repr: str
    params_m: float  # active params for the MoE (its whole point)
    acc: float  # config_exact (structured rows) or L2 pass-rate (RTL rows) on test_id
    j_design: float


# correctness = config_exact where the row emits a config, L2 pass-rate where it emits RTL
POINTS = [
    Point("from-scratch 10M", "from-scratch", "L_cfg", 9.6, 0.887, 4.88),
    Point("from-scratch 50M", "from-scratch", "L_cfg", 45.0, 0.800, 9.02),
    Point("from-scratch 125M", "from-scratch", "L_cfg", 117.0, 0.900, 9.77),
    Point("from-scratch 350M", "from-scratch", "L_cfg", 354.4, 0.825, 19.69),
    Point("QLoRA 32B", "LoRA-SFT", "L_cfg", 32000, 1.000, 858.48),
    # n=5 bf16-deterministic: 0.18 +/- 0.22, NOT above the 0.17 few-shot baseline by >1 std
    Point("bf16-SFT 32B", "LoRA-SFT", "L_hmatrix", 32000, 0.18, 55980),
    Point("full-SFT 1.5B", "full-SFT", "L_cfg", 1500, 0.975, 130.08),
    Point("CPT->SFT 1.5B", "CPT-SFT", "L_cfg", 1500, 1.000, 287.83),
    Point("verifier-RL 1.5B", "verifier-RL", "L_cfg", 1500, 1.000, 284.56),
    Point("RAG 32B k=3", "RAG", "L_cfg", 32000, 1.000, 1754.81),
    Point("nn-copy", "nn-copy", "L_cfg", 0.05, 0.000, 0.01),
    Point("few-shot 32B", "few-shot", "L_cfg", 32000, 0.83, 1580),
    Point("few-shot 32B", "few-shot", "L_hmatrix", 32000, 0.17, 90698),
    Point("few-shot 32B", "few-shot", "L_param", 32000, 0.17, 128305),
    Point("few-shot 32B", "few-shot", "L_raw", 32000, 0.17, 114235),
    Point("few-shot MoE", "few-shot", "L_cfg", 3000, 0.83, 518),
    Point("few-shot MoE", "few-shot", "L_param", 3000, 0.17, 89004),
    Point("few-shot MoE", "few-shot", "L_raw", 3000, 0.17, 87167),
]
COLOR = {"L_cfg": "#1f5fa8", "L_param": "#2a9d3a", "L_raw": "#b02020", "L_hmatrix": "#7a4fbf"}


def _pareto_front(pts: list[Point]) -> list[Point]:
    """Non-dominated: no other point has >= accuracy at <= energy."""
    front = [p for p in pts if not any(
        q is not p and q.j_design <= p.j_design and q.acc >= p.acc
        and (q.j_design < p.j_design or q.acc > p.acc) for q in pts)]
    return sorted(front, key=lambda p: p.j_design)


def plot_f3(out_dir: Path) -> None:
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for repr_ in ("L_cfg", "L_param", "L_raw"):
        ps = [p for p in POINTS if p.repr == repr_]
        ax.scatter([p.j_design for p in ps], [p.acc for p in ps],
                   s=[40 + 22 * (p.params_m ** 0.33) for p in ps],
                   c=COLOR[repr_], alpha=0.75, edgecolors="black", linewidths=0.5, label=repr_)
    front = _pareto_front(POINTS)
    ax.plot([p.j_design for p in front], [p.acc for p in front], "k--", lw=1.0, alpha=0.6,
            label="Pareto frontier", zorder=0)
    for p in POINTS:
        if p.label in {"from-scratch 10M", "QLoRA 32B", "RAG 32B k=3", "few-shot 32B", "nn-copy"}:
            ax.annotate(p.label, (p.j_design, p.acc), fontsize=7,
                        xytext=(6, -3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("J / design  (log — inference energy)")
    ax.set_ylabel("correctness  (config-exact / L2 pass-rate, test_id)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("F3 — accuracy vs energy. The 10M L_cfg model owns the low-energy corner.")
    ax.grid(alpha=0.3)
    ax.legend(loc="center right", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"f3_pareto.{ext}", dpi=200, bbox_inches="tight")


def master_t2() -> str:
    reps = ["L_raw", "L_param", "L_hmatrix", "L_cfg"]
    regimes = ["few-shot", "nn-copy", "RAG", "LoRA-SFT", "full-SFT", "CPT-SFT",
               "verifier-RL", "from-scratch"]
    cell: dict[tuple[str, str], str] = {}
    for p in POINTS:
        prev = cell.get((p.regime, p.repr))
        # keep the best-accuracy point per (regime, repr) for the headline cell
        if prev is None or p.acc > float(prev.split("@")[0]):
            cell[(p.regime, p.repr)] = f"{p.acc:.2f}@{p.j_design:.0f}J"
    out = ["# T2 (master) — regime x representation, correctness @ J/design (test_id)", "",
           "| regime \\ repr | " + " | ".join(reps) + " |", "|---|" + "---|" * len(reps)]
    for rg in regimes:
        row = [cell.get((rg, r), "—") for r in reps]
        out.append(f"| {rg} | " + " | ".join(row) + " |")
    out += [
        "",
        "All 4 rungs run for the few-shot regime (the token-wall study); all 8 regimes at L_cfg. "
        "`—` cells are intentionally not run — you do not fine-tune a model to emit 44k tokens of "
        "flat RTL; that infeasibility is the finding.",
        "RTL rows scored by L2; structured by config-exact. Figure: `f3_pareto.pdf`.",
    ]
    return "\n".join(out) + "\n"


def main() -> int:
    out_dir = Path(__file__).resolve().parents[1] / "results" / "pareto"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_f3(out_dir)
    (Path(__file__).resolve().parents[1] / "docs" / "T2_master.md").write_text(master_t2())
    print(master_t2())
    print(f"wrote {out_dir}/f3_pareto.{{pdf,png}} and docs/T2_master.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
