"""C reference-model emission (P1.6 executable artifact).

A self-contained C SECDED encoder/decoder with a self-test main — a candidate second
oracle for C-vs-RTL co-simulation. Valid for codeword width <= 64 (the template
emits ``#error`` above that; wider widths need a multiword model — TODO).
"""

from __future__ import annotations

import random

from ..codes.hmatrix import HMatrix
from ..templating import env


def _vectors(k: int, count: int) -> list[int]:
    vectors = [0, (1 << k) - 1]
    rng = random.Random(20260713 + k)  # fixed seed -> deterministic output
    while len(vectors) < count:
        vectors.append(rng.getrandbits(k))
    return vectors[:count]


def render_ref_model(h: HMatrix, num_vectors: int = 6) -> str:
    return env().get_template("ref_model.c.j2").render(
        k=h.k, r=h.r, n=h.n, columns=list(h.columns), vectors=_vectors(h.k, num_vectors)
    )
