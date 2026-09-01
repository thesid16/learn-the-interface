"""The model registry: what the demo can query, and each model's measured stats.

Three kinds of entry:
  * local   — a from-scratch artifact under demo/models/, run live on this CPU.
  * remote  — a big model on the aicoe GPU box, queried live over SSH (best-effort;
              falls back to the measured card if aicoe is unreachable).
  * (measured stats travel on every entry, from RESULTS.lock, for the comparison plot.)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

MODELS_DIR = Path(__file__).resolve().parent / "models"

# Canonical measured numbers (RESULTS.lock / paper Table III). config_exact on test_id;
# j_correct = J per correct design (J/design / pass). Used for the Pareto + the cards.
MEASURED: dict[str, dict[str, Any]] = {
    "scratch2_10M":  {"acc": 0.887, "j_design": 0.44, "j_correct": 0.50},
    "scratch2_50M":  {"acc": 0.800, "j_design": 9.0,  "j_correct": 11.3},
    "scratch2_125M": {"acc": 0.900, "j_design": 9.8,  "j_correct": 10.9},
    "scratch2_350M": {"acc": 0.825, "j_design": 19.7, "j_correct": 23.9},
}

# Big models on aicoe. `remote` = the aicoe model dir (ModelScope cache) + prompt style.
# `live` marks whether a single query is fast enough to run in front of an audience.
REMOTE: list[dict[str, Any]] = [
    {
        "id": "qwen1_5b_fewshot", "label": "Qwen2.5-Coder-1.5B (few-shot)",
        "family": "dense 1.5B", "params_m": 1500, "repr": "L_cfg",
        "modelscope": "Qwen/Qwen2.5-Coder-1.5B-Instruct", "style": "fewshot", "live": True,
        "measured": {"acc": 0.60, "j_correct": None},
        "note": "small base coder, few-shot — fast enough to query live on the GPU box",
    },
    {
        "id": "qwen32b_fewshot", "label": "Qwen2.5-Coder-32B (few-shot)",
        "family": "dense 32B", "params_m": 32000, "repr": "L_cfg",
        "modelscope": "Qwen/Qwen2.5-Coder-32B-Instruct", "style": "fewshot", "live": True,
        "measured": {"acc": 0.83, "j_correct": 1580},
        "note": "loads 4-bit on the GPU box (~30 s first load); the most accurate big model",
    },
]

# Extra measured points that complete the accuracy/energy story but aren't wired for live query.
MEASURED_ONLY: list[dict[str, Any]] = [
    {"id": "qwen32b_qlora", "label": "QLoRA 32B", "family": "dense 32B", "params_m": 32000,
     "repr": "L_cfg", "measured": {"acc": 1.00, "j_correct": 814},
     "note": "perfect accuracy, but ~1600x the 10M's energy per correct design"},
    {"id": "moe_zeroshot", "label": "MoE 30B-A3B (zero-shot)", "family": "MoE 3B-active",
     "params_m": 30000, "repr": "L_cfg", "measured": {"acc": 0.36, "j_correct": 947},
     "note": "3B active params — lower energy than the dense 32B, at some accuracy cost"},
    {"id": "qwen1_5b_rl", "label": "verifier-RL 1.5B", "family": "dense 1.5B", "params_m": 1500,
     "repr": "L_cfg", "measured": {"acc": 1.00, "j_correct": 285},
     "note": "bootstrapped 0.25 -> 1.00 from the oracle reward alone"},
    {"id": "rag_32b", "label": "RAG k=3 32B", "family": "dense 32B", "params_m": 32000,
     "repr": "L_cfg", "measured": {"acc": 1.00, "j_correct": 1755},
     "note": "retrieval-augmented — the most expensive route per correct design"},
]


def local_models() -> list[dict[str, Any]]:
    """Discover exported from-scratch artifacts under demo/models/."""
    out: list[dict[str, Any]] = []
    if not MODELS_DIR.exists():
        return out
    for d in sorted(MODELS_DIR.glob("scratch2_*")):
        meta_f = d / "model_meta.json"
        if not (meta_f.exists() and (d / "weights.pt").exists()):
            continue
        meta = json.loads(meta_f.read_text())
        mid = meta["name"]
        out.append({
            "id": mid, "label": f"from-scratch {meta['size']}", "family": "from-scratch",
            "kind": "local", "params_m": meta["num_params_m"], "repr": "L_cfg",
            "artifact": str(d), "meta": meta,
            "measured": MEASURED.get(mid, {}),
            "note": "runs live on this laptop CPU — emits the config, ecc-gen does the rest",
        })
    out.sort(key=lambda e: e["params_m"])  # 10M, 50M, 125M, 350M — not lexical
    return out


def all_entries() -> dict[str, Any]:
    """Everything the UI shows: local (live), remote (aicoe), and measured-only points."""
    local = local_models()
    remote = [{**r, "kind": "remote"} for r in REMOTE]
    measured = [{**m, "kind": "measured"} for m in MEASURED_ONLY]
    return {"local": local, "remote": remote, "measured_only": measured}


def find(model_id: str) -> dict[str, Any] | None:
    for e in local_models():
        if e["id"] == model_id:
            return e
    for r in REMOTE:
        if r["id"] == model_id:
            return {**r, "kind": "remote"}
    return None
