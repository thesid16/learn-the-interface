"""F4 — lifted from-scratch scaling curve (RQ5).

Renders results/scratch2_sweep/rq5_scaling.{pdf,png} from the 2026-07-14 aicoe sweep
(stabilized recipe). Deps: matplotlib. Run: python scripts/plot_rq5_scaling.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# params in millions; metrics on the two held-out splits (test_id = 3,584 product configs)
PARAMS = [9.6, 45.0, 117.0, 354.4]
LABELS = ["10M", "50M", "125M", "350M"]
CFG_ID = [0.887, 0.800, 0.900, 0.825]
CFG_OOD = [0.662, 0.713, 0.700, 0.700]
JC_ID = [5.5, 11.3, 10.9, 23.9]
JC_OOD = [7.3, 10.5, 16.0, 28.7]
# dense-QLoRA (Qwen2.5-Coder-32B) J/correct on test_id, measured 2026-07-14 (config_exact 1.0)
QLORA_JC = 858.5

BLUE, ORANGE, RED = "#1f5fa8", "#e07b1a", "#b02020"

plt.rcParams.update(
    {"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.3}
)
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 3.1))

# (a) accuracy saturates — flat across a 35x parameter range
ax_a.semilogx(PARAMS, CFG_ID, "o-", color=BLUE, label="test_id")
ax_a.semilogx(PARAMS, CFG_OOD, "s--", color=ORANGE, label="test_ood_width")
ax_a.set_xlabel("parameters (M, log)")
ax_a.set_ylabel("config_exact (formal match)")
ax_a.set_title("(a) accuracy saturates at 10M")
ax_a.set_ylim(0.0, 1.05)
ax_a.set_xticks(PARAMS)
ax_a.set_xticklabels(LABELS)
ax_a.legend(loc="lower left", fontsize=8)
ax_a.annotate(
    r"flat: +35$\times$ params, ~0 gain",
    xy=(117, 0.9), xytext=(12, 0.35), fontsize=8,
    arrowprops={"arrowstyle": "->", "color": "gray"},
)

# (b) energy per correct design — 10M optimal, whole track >> QLoRA
ax_b.loglog(PARAMS, JC_ID, "o-", color=BLUE, label="from-scratch (test_id)")
ax_b.loglog(PARAMS, JC_OOD, "s--", color=ORANGE, label="from-scratch (OOD-width)")
ax_b.axhline(QLORA_JC, color=RED, ls=":", lw=1.6)
ax_b.text(26, QLORA_JC * 1.2, f"dense-QLoRA (32B)  {QLORA_JC:.0f} J", color=RED, fontsize=8)
ax_b.set_xlabel("parameters (M, log)")
ax_b.set_ylabel("J / correct-design (log)")
ax_b.set_title("(b) 10M is J/correct-optimal")
ax_b.set_xticks(PARAMS)
ax_b.set_xticklabels(LABELS)
ax_b.set_ylim(3, 2000)
ax_b.legend(loc="lower right", fontsize=8)
# full-gap arrow: 10M from-scratch (5.5 J) up to the QLoRA line
ax_b.annotate(
    "", xy=(10.5, QLORA_JC), xytext=(10.5, 5.5),
    arrowprops={"arrowstyle": "<->", "color": RED, "lw": 1.2},
)
ax_b.text(11.6, 70, r"~156$\times$", color=RED, fontsize=9, ha="left", fontweight="bold")

fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "results" / "scratch2_sweep"
out.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(out / f"rq5_scaling.{ext}", dpi=200, bbox_inches="tight")
print(f"wrote {out}/rq5_scaling.{{pdf,png}}")
