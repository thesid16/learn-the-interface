"""Flat combinational SECDED encoder emission (P1.4).

The golden-equivalent `L_raw` form: one XOR reduction per check bit, fully expanded.
Depends on ``bits`` alone (module name carries the width).
"""

from __future__ import annotations

from ..codes.hmatrix import HMatrix
from ..templating import env
from ._context import equations


def render_encoder(h: HMatrix, module: str = "ecc_encoder") -> str:
    return env().get_template("encoder.v.j2").render(
        module=module, k=h.k, r=h.r, n=h.n, equations=equations(h)
    )
