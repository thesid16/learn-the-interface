"""Few-shot demonstration construction for the RAG row — pure Python, no torch (so it's tested)."""

from __future__ import annotations

from ecc_gen.spec import EccConfig

from ..rag import RagIndex
from ..scratch.data import build_pairs


def build_demos(index: RagIndex, query: EccConfig, k: int) -> list[tuple[str, str]]:
    """The k retrieved ``(NL spec, canonical config JSON)`` demonstrations, nearest-first.

    Each retrieved *train* config becomes a labelled example: its NL spec paired with its own
    canonical JSON — the exact target the model is asked to produce. Retrieval is by parameter
    distance, so on width-overlapping queries the demos are near-exact, while on OOD widths they
    force the base model to interpolate rather than copy. ``build_pairs([d], nl_per=1)[0]`` yields
    ``(synth_nl(d), target_text(d))`` for a single config.
    """
    return [build_pairs([d], nl_per=1)[0] for d in index.retrieve(query, k=k)]
