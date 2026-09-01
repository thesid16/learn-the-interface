"""ecc-train — model tracks (Phases 3-4).

Track A adapts open-weight models (A0 zero-shot … A6 verifier-RL); Track B trains from
scratch. GPU rows run on the aicoe server (torch cu128, Blackwell). Two retrieval rows share
one index (``rag.RagIndex``): **nn-copy** (``ecc-train nn-copy``, pure-Python) returns the
nearest golden by config distance — a memorization probe that must fail on width-disjoint
splits; **RAG** (``ecc-rag``) few-shots the k nearest into the base model and generates.
"""

from __future__ import annotations
