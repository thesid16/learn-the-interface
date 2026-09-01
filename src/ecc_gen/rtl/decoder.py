"""Flat combinational SECDED decoder emission (P1.4).

Recomputes the syndrome, corrects the single-bit error whose column equals the syndrome
(odd weight), and flags a double error on a nonzero even-weight syndrome. Mirrors
``HMatrix.decode`` exactly; the self-checking testbench proves the RTL matches.
"""

from __future__ import annotations

from ..codes.hmatrix import HMatrix
from ..templating import env
from ._context import data_columns, equations


def render_decoder(h: HMatrix, module: str = "ecc_decoder") -> str:
    return env().get_template("decoder.v.j2").render(
        module=module, k=h.k, r=h.r, n=h.n, equations=equations(h), data_cols=data_columns(h)
    )
