"""Self-checking SECDED testbench emission (P1.9 seed, needed by ecc-bench L2).

Instantiates the emitted encoder + decoder and, in pure Verilog, injects every 1-bit
error (asserts corrected) and every 2-bit error (asserts detected) across a deterministic
set of data vectors. Prints SECDED_TB_PASS on success. Meant for small widths.
"""

from __future__ import annotations

import random

from ..codes.hmatrix import HMatrix
from ..templating import env
from .wrapper import decoder_module, encoder_module


def _vectors(k: int, count: int) -> list[int]:
    vectors = [0, (1 << k) - 1]
    rng = random.Random(20260713 + k)  # fixed seed → deterministic output
    while len(vectors) < count:
        vectors.append(rng.getrandbits(k))
    return vectors[:count]


def render_testbench(h: HMatrix, num_vectors: int = 6) -> str:
    return env().get_template("tb_secded.v.j2").render(
        k=h.k,
        r=h.r,
        n=h.n,
        encoder_module=encoder_module(h.k),
        decoder_module=decoder_module(h.k),
        vectors=_vectors(h.k, num_vectors),
    )
