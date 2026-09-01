"""Synthesis-script emission (P1.6).

Emits a Yosys script (the open-tool path used by ecc-bench L4). A commercial flow
(Design Compiler + a foundry library) would be a drop-in alternative for licensed PPA.
"""

from __future__ import annotations

from ..spec.config import EccConfig
from ..templating import env


def render_synth(cfg: EccConfig, top: str = "ecc_wrapper", liberty: str | None = None) -> str:
    return env().get_template("synth.ys.j2").render(
        encoder_file=f"encoder{cfg.bits}.v",
        decoder_file=f"decoder{cfg.bits}.v",
        wrapper_file="wrapper.v",
        top=top,
        liberty=liberty,
    )
