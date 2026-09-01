"""Parameterised SECDED emission (the `L_param` rung of the representation ladder).

Same codec as the flat form, but as generate-loops over an H-matrix passed as a flat
K*R-bit parameter — compact and roughly width-independent in code size, which is the whole
point of the ladder (P2.3): the model writes far fewer tokens than the flat `L_raw` form.
"""

from __future__ import annotations

from ..codes.hmatrix import HMatrix
from ..templating import env


def hmat_bits(h: HMatrix) -> str:
    """The H-matrix as a K*R-bit string: bit (i*K + j) set iff column j has row i."""
    value = 0
    for i in range(h.r):
        for j in range(h.k):
            if (h.columns[j] >> i) & 1:
                value |= 1 << (i * h.k + j)
    return format(value, f"0{h.k * h.r}b")


def render_encoder_param(h: HMatrix, module: str = "ecc_encoder") -> str:
    return env().get_template("encoder_param.v.j2").render(
        module=module, k=h.k, r=h.r, hmat_bits=hmat_bits(h)
    )


def render_decoder_param(h: HMatrix, module: str = "ecc_decoder") -> str:
    return env().get_template("decoder_param.v.j2").render(
        module=module, k=h.k, r=h.r, hmat_bits=hmat_bits(h)
    )
