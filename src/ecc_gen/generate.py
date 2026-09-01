"""Top-level generator: a validated config -> the artifact fileset (P1.4-P1.6).

The reusable entry point the API and data engine import (never shelling out to a CLI).
Illegal configs are refused (L5), not silently generated. Output is byte-reproducible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .codes import hmatrix_for_bits
from .codes.hmatrix import HMatrix
from .flows import render_ref_model, render_synth
from .rtl import (
    decoder_module,
    encoder_module,
    render_decoder,
    render_encoder,
    render_testbench,
    render_wrapper,
)
from .spec.config import EccConfig, canonical_config, config_sha, validate
from .spec.derived import derived_values
from .spec.param_space import ParamSpace


class IllegalConfigError(ValueError):
    """Raised when a config violates the parameter domain or a legality rule."""


@dataclass(frozen=True)
class Design:
    config_sha: str
    files: dict[str, str]


def _require_legal(cfg: EccConfig, space: ParamSpace) -> None:
    violations = validate(cfg, space)
    if violations:
        raise IllegalConfigError("; ".join(f"{v.rule_id}: {v.message}" for v in violations))


def _rtl_files(cfg: EccConfig, h: HMatrix, space: ParamSpace) -> dict[str, str]:
    return {
        f"encoder{cfg.bits}.v": render_encoder(h, encoder_module(cfg.bits)),
        f"decoder{cfg.bits}.v": render_decoder(h, decoder_module(cfg.bits)),
        "wrapper.v": render_wrapper(cfg, space),
    }


def _manifest(cfg: EccConfig, space: ParamSpace, filenames: list[str]) -> str:
    payload = {
        "config": canonical_config(cfg),
        "config_sha": config_sha(cfg),
        "derived": derived_values(cfg.bits, cfg.words, space),
        "ecc": {"scheme": "secded_hamming", "construction": "hsiao"},
        "files": sorted(filenames),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def generate_rtl(cfg: EccConfig, space: ParamSpace) -> dict[str, str]:
    """Just the three synthesisable RTL files (encoder/decoder/wrapper)."""
    _require_legal(cfg, space)
    return _rtl_files(cfg, hmatrix_for_bits(cfg.bits, space), space)


def generate_files(cfg: EccConfig, space: ParamSpace) -> dict[str, str]:
    """The full artifact fileset: RTL + testbench + synth script + manifest (+ C model)."""
    _require_legal(cfg, space)
    h = hmatrix_for_bits(cfg.bits, space)
    files = _rtl_files(cfg, h, space)
    files["tb.v"] = render_testbench(h)
    files["synth/synth.ys"] = render_synth(cfg)
    if cfg.executable:
        files["ref_model.c"] = render_ref_model(h)
    files["manifest.json"] = _manifest(cfg, space, list(files))
    return files


def generate_design(cfg: EccConfig, space: ParamSpace) -> Design:
    return Design(config_sha=config_sha(cfg), files=generate_files(cfg, space))
