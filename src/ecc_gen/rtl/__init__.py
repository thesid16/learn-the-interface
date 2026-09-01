"""RTL emission via Jinja2 (P1.4 encoder/decoder, P1.5 wrapper, P1.9 testbench).

Hard rule (CONVENTIONS.md invariant 6): RTL is emitted **only** through the templates in
``templates/``. No f-string Verilog, anywhere. Output is deterministic and
byte-reproducible: no timestamps, hostnames, or unordered iteration.
"""

from __future__ import annotations

from .decoder import render_decoder
from .encoder import render_encoder
from .param import render_decoder_param, render_encoder_param
from .testbench import render_testbench
from .wrapper import decoder_module, encoder_module, render_wrapper

__all__ = [
    "decoder_module",
    "encoder_module",
    "render_decoder",
    "render_decoder_param",
    "render_encoder",
    "render_encoder_param",
    "render_testbench",
    "render_wrapper",
]
