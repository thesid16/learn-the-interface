"""ecc-bench — the L0-L5 verification harness (Phase 5).

One oracle, four uses: the acceptance gate for the Python rewrite, the validator for every
training example, the scorer for every model, and the trust panel in the UI. L0 lint · L1
elaborate · L2 sim + fault injection (`verify.py`); L3 formal equivalence + L4 synth/area
(`formal.py`, yosys); L5 illegal-config refusal (`refusal.py`). L3/L4 run in the aicoe `eda`
env. Runs sandboxed — it executes EDA tools on model-generated Verilog.
"""

from __future__ import annotations

from .formal import formal_equiv, synth_area
from .refusal import RefusalOutcome, classify_refusal, score_refusal
from .verify import LevelResult, Verdict, module_names, verify_secded_rtl

__all__ = [
    "LevelResult",
    "RefusalOutcome",
    "Verdict",
    "classify_refusal",
    "formal_equiv",
    "module_names",
    "score_refusal",
    "synth_area",
    "verify_secded_rtl",
]
