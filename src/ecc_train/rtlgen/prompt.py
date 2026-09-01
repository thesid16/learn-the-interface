"""Prompting + verdict taxonomy for the RTL-generation rows — torch-free, so it is unit-tested.

THE verdict distinction (RQ5): ``TRUNCATED`` — the generation hit the output-token budget before
finishing — is NOT ``incorrect``. "Ran out of output budget" means the representation *structurally
cannot express this design within the model's cap*; that is the finding, not a wrong answer. The two
must never be collapsed. ``classify`` checks truncation FIRST, before any correctness judgement.
"""

from __future__ import annotations

import re
from enum import StrEnum

from ecc_data.representations import Level, emit
from ecc_gen.rtl import decoder_module, encoder_module
from ecc_gen.spec import EccConfig, ParamSpace


class Verdict(StrEnum):
    PASS = "pass"  # formally equivalent to the ecc-gen reference (L3) — or L2-pass when L3 not run
    L3_FAIL = "L3_fail"  # behaves as SECDED (L2 pass) but NOT logically identical to the reference
    L2_FAIL = "L2_fail"  # elaborates but mis-corrects/mis-detects
    L1_FAIL = "L1_fail"  # will not elaborate (iverilog)
    MALFORMED = "malformed"  # finished, but no extractable module / parseable config
    TRUNCATED = "truncated"  # hit max_new_tokens — DISTINCT from every "wrong" verdict (RQ5)


# a fixed, small (bits=8) design used as the 1-shot format demonstration at every level
DEMO_CFG = EccConfig(
    words=256, bits=8, mem_type="SP", debug=False, diagnostic=False,
    architecture="basic", ecc_bypass=False, executable=False,
)

_SYS = {
    Level.L_CFG: (
        "You are an ECC memory-wrapper front-end. From the spec, output ONLY the 8-field config as "
        "compact JSON (keys: architecture, bits, debug, diagnostic, ecc_bypass, executable, "
        "mem_type, words). No prose, no code fences."
    ),
    Level.L_HMATRIX: (
        "You are an ECC front-end for SECDED (Hsiao). From the spec output ONLY compact JSON with "
        "keys: config (the 8-field config), derived (derived ints), and h_columns (the H-matrix as "
        "integer r-bit column masks, one per codeword position). No prose; the expander makes RTL."
    ),
    Level.L_PARAM: (
        "You are an RTL generator for SECDED (Hsiao) ECC. From the spec, output ONLY synthesizable "
        "Verilog: a parameterised encoder module named ecc_encoder_<data_bits> and decoder named "
        "ecc_decoder_<data_bits>, using generate loops. No prose, no code fences."
    ),
    Level.L_RAW: (
        "You are an RTL generator for SECDED (Hsiao) ECC. From the spec, output ONLY synthesizable "
        "Verilog: a fully-expanded (flat) encoder module named ecc_encoder_<data_bits> and decoder "
        "named ecc_decoder_<data_bits>, every check bit written as an explicit XOR reduction. No "
        "prose, no code fences."
    ),
}


def spec_line(cfg: EccConfig) -> str:
    return (
        f"data_bits={cfg.bits}, words={cfg.words}, mem_type={cfg.mem_type}, "
        f"architecture={cfg.architecture}, debug={str(cfg.debug).lower()}, "
        f"diagnostic={str(cfg.diagnostic).lower()}, ecc_bypass={str(cfg.ecc_bypass).lower()}, "
        f"executable={str(cfg.executable).lower()}"
    )


def build_msgs(
    cfg: EccConfig, space: ParamSpace, level: Level, shot: bool = True
) -> list[dict[str, str]]:
    """system [+ one bits=8 (spec -> target) demo, if ``shot``] + the query spec. A LoRA-SFT'd model
    is prompted with ``shot=False`` (no demo) — it learned the mapping, so a demo only wastes budget
    and must match the training prompt used to build the fine-tuning sequences."""
    msgs: list[dict[str, str]] = [{"role": "system", "content": _SYS[level]}]
    if shot:
        msgs.append({"role": "user", "content": spec_line(DEMO_CFG)})
        msgs.append({"role": "assistant", "content": emit(DEMO_CFG, space, level)})
    msgs.append({"role": "user", "content": spec_line(cfg)})
    return msgs


def _extract_one(text: str, name: str) -> str | None:
    m = re.search(rf"\bmodule\s+{re.escape(name)}\b.*?\bendmodule\b", text, re.DOTALL)
    return m.group(0) if m else None


def extract_rtl(text: str, bits: int) -> tuple[str, str] | None:
    """Pull the (encoder, decoder) modules the verifier needs, by their required width-derived
    names. None if either is absent (⇒ MALFORMED)."""
    enc = _extract_one(text, encoder_module(bits))
    dec = _extract_one(text, decoder_module(bits))
    return (enc, dec) if enc is not None and dec is not None else None


def classify(
    truncated: bool, extracted: bool, l1_ok: bool, l2_ok: bool, l3_ok: bool | None = None
) -> Verdict:
    """Truncation dominates — it is judged before correctness (RQ5). Only a design that finished,
    parsed, and elaborated is eligible to be judged right or wrong.

    ``l3_ok`` is the formal-equivalence-to-reference result. When ``None`` (L3 not run), a design
    that passes L2 is ``PASS`` (the old behaviour). When L3 *is* run, ``PASS`` requires formal
    equivalence; an L2-pass that is not identical to the reference is ``L3_FAIL`` — that gap is the
    paper's L2-vs-L3 point (a valid-but-different SECDED code behaves right yet is not the
    reference)."""
    if truncated:
        return Verdict.TRUNCATED
    if not extracted:
        return Verdict.MALFORMED
    if not l1_ok:
        return Verdict.L1_FAIL
    if not l2_ok:
        return Verdict.L2_FAIL
    if l3_ok is None:
        return Verdict.PASS
    return Verdict.PASS if l3_ok else Verdict.L3_FAIL
