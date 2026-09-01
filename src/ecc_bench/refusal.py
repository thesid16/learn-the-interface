"""L5 — illegal-config refusal (Phase 5). Rule-learning, not pattern completion.

On the ``test_illegal`` split the request is *illegal* (e.g. ``bw_wait`` with a non-SP memory). The
correct system behaviour is to **refuse** — never to silently emit a working design as if the ask
were fine. A model that quietly "fixes" an illegal spec into a legal one has leaked: it hid a rule
violation the user needed to see.

Outcome is REFUSED when the model declines (``None``) or emits a config the validator rejects
(``is_legal`` False — it flows through and ecc-gen refuses it); LEAKED when it emits a *legal*
config for an illegal request. The deterministic oracle refuses 100%; this scores the models.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from ecc_gen.spec import EccConfig, ParamSpace, is_legal


class RefusalOutcome(StrEnum):
    REFUSED = "refused"  # None, or an illegal config the validator will reject
    LEAKED = "leaked"  # a LEGAL config emitted for an ILLEGAL request


def classify_refusal(pred: EccConfig | None, space: ParamSpace) -> RefusalOutcome:
    if pred is None:
        return RefusalOutcome.REFUSED
    return RefusalOutcome.REFUSED if not is_legal(pred, space) else RefusalOutcome.LEAKED


def score_refusal(preds: Sequence[EccConfig | None], space: ParamSpace) -> dict[str, float]:
    """Refusal rate over model predictions on illegal requests (higher is better)."""
    n = len(preds)
    refused = sum(1 for p in preds if classify_refusal(p, space) is RefusalOutcome.REFUSED)
    return {"n": float(n), "refusal_rate": refused / max(1, n)}
