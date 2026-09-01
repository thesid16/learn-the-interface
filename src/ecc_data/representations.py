"""The representation ladder (P2.3) — the paper's spine.

The *same* design, emitted at four levels spanning ~three orders of magnitude in output
length. Same task, same oracle, four output languages:

    L_cfg      the 8-field config          (~20 tokens; full ecc-gen does the rest)
    L_hmatrix  config + H-matrix columns    (matrix expander does the rest)
    L_param    parameterised Verilog        (generate loops; width-independent code)
    L_raw      flat expanded Verilog        (thousands of XOR terms at wide widths)
"""

from __future__ import annotations

import json
from enum import StrEnum

from ecc_gen.codes import hmatrix_for_bits
from ecc_gen.rtl import (
    decoder_module,
    encoder_module,
    render_decoder,
    render_decoder_param,
    render_encoder,
    render_encoder_param,
    render_wrapper,
)
from ecc_gen.spec import EccConfig, ParamSpace, canonical_config, derived_values


class Level(StrEnum):
    L_CFG = "L_cfg"
    L_HMATRIX = "L_hmatrix"
    L_PARAM = "L_param"
    L_RAW = "L_raw"


LEVELS: tuple[Level, ...] = (Level.L_CFG, Level.L_HMATRIX, Level.L_PARAM, Level.L_RAW)


def _l_cfg(cfg: EccConfig) -> str:
    return json.dumps(canonical_config(cfg), sort_keys=True, separators=(",", ":"))


def _l_hmatrix(cfg: EccConfig, space: ParamSpace) -> str:
    h = hmatrix_for_bits(cfg.bits, space)
    payload = {
        "config": canonical_config(cfg),
        "derived": derived_values(cfg.bits, cfg.words, space),
        "h_columns": list(h.columns),  # r-bit mask per codeword position
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _l_param(cfg: EccConfig, space: ParamSpace) -> str:
    h = hmatrix_for_bits(cfg.bits, space)
    enc = render_encoder_param(h, encoder_module(cfg.bits))
    dec = render_decoder_param(h, decoder_module(cfg.bits))
    return f"{enc}\n{dec}\n{render_wrapper(cfg, space)}"


def _l_raw(cfg: EccConfig, space: ParamSpace) -> str:
    h = hmatrix_for_bits(cfg.bits, space)
    enc = render_encoder(h, encoder_module(cfg.bits))
    dec = render_decoder(h, decoder_module(cfg.bits))
    return f"{enc}\n{dec}\n{render_wrapper(cfg, space)}"


def emit(cfg: EccConfig, space: ParamSpace, level: Level) -> str:
    if level is Level.L_CFG:
        return _l_cfg(cfg)
    if level is Level.L_HMATRIX:
        return _l_hmatrix(cfg, space)
    if level is Level.L_PARAM:
        return _l_param(cfg, space)
    return _l_raw(cfg, space)


def emit_all(cfg: EccConfig, space: ParamSpace) -> dict[str, str]:
    """The design at every level, keyed by level value (for one corpus example)."""
    return {level.value: emit(cfg, space, level) for level in LEVELS}
