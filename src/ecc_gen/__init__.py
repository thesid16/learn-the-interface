"""ecc_gen — the deterministic ECC memory-wrapper generator (the oracle).

Built from ``configs/param_space.yaml`` and ``docs/SPEC.md``. ecc-gen is the reference
generator: it defines correctness, and the whole package is releasable.

Phase-1 core lives in:
    ecc_gen.spec   — parameter space, legality rules, config schema + hashing (P1.1, P1.2)
    ecc_gen.codes  — SECDED H-matrix construction, encode/decode (P1.3)
    ecc_gen.rtl    — RTL emission via Jinja2 (P1.4, P1.5 — next increment)
    ecc_gen.flows  — synth/ATPG/executable artifacts (P1.6 — later)
"""

__version__ = "0.0.1"
