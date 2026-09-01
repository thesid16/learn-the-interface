"""Split protocol + splits.lock (P2.8) — sacred.

Because ``encoder<n>.v`` depends on ``bits`` alone, a random config split leaks labels: the
same encoder appears in train and test. This protocol makes the split **width-disjoint** by
construction — train widths exclude every product and OOD-width bit — so the leakage-critical
test sets (``test_id``, ``test_ood_width``) contain widths (hence encoders) *never* seen in
training. Compositional (``test_ood_combo``) and illegal (``test_illegal``) sets are likewise
held out by construction. ``val`` shares the train distribution but is config-disjoint.

``splits.lock`` pins every fixed set by config_sha; train is spec-defined (seed + count) and
excludes all pinned shas. It is committed and never regenerated — only *verified*.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ecc_gen.determinism import iter_product_configs
from ecc_gen.spec import EccConfig, ParamSpace, config_sha

from . import sampler

LOCK_VERSION = 1

# The compositional cell held out of training (a legal combo) -> test_ood_combo.
HELD_OUT_COMBO: dict[str, Any] = {"mem_type": "DPREG", "diagnostic": True, "debug": True}
# Widths reserved for extrapolation testing (never trained on).
OOD_WIDTH_BITS: tuple[int, ...] = (700, 900, 1024)

DEFAULT_COUNTS: dict[str, int] = {
    "train": 200_000,
    "val": 2_000,
    "test_ood_width": 1_000,
    "test_ood_combo": 1_000,
    "test_illegal": 500,
}
FIXED_SPLITS = ("test_id", "test_ood_width", "test_ood_combo", "test_illegal", "val")


@dataclass(frozen=True)
class SplitProtocol:
    seed: int
    bits_min: int
    bits_max: int
    words_min: int
    words_max: int
    product_bits: tuple[int, ...]
    ood_width_bits: tuple[int, ...]
    held_out_combo: dict[str, Any]
    counts: dict[str, int]

    def train_widths(self) -> list[int]:
        reserved = set(self.product_bits) | set(self.ood_width_bits)
        return [b for b in range(self.bits_min, self.bits_max + 1) if b not in reserved]

    @property
    def words_range(self) -> tuple[int, int]:
        return (self.words_min, self.words_max)


def default_protocol(space: ParamSpace, seed: int = 20260713) -> SplitProtocol:
    bmin, bmax = space.train_bounds("bits")
    wmin, wmax = space.train_bounds("words")
    return SplitProtocol(
        seed=seed,
        bits_min=bmin,
        bits_max=bmax,
        words_min=wmin,
        words_max=wmax,
        product_bits=tuple(space.product_grid("bits")),
        ood_width_bits=OOD_WIDTH_BITS,
        held_out_combo=dict(HELD_OUT_COMBO),
        counts=dict(DEFAULT_COUNTS),
    )


def _fixed_split_configs(p: SplitProtocol, space: ParamSpace) -> dict[str, list[EccConfig]]:
    """The enumerable (non-train) splits, generated deterministically from the protocol."""
    id_cfgs = list(iter_product_configs(space))
    ood_width = sampler.sample_configs(
        space, n=p.counts["test_ood_width"], seed=p.seed + 2,
        bits_pool=p.ood_width_bits, words_range=p.words_range,
    )
    ood_combo = sampler.sample_configs(
        space, n=p.counts["test_ood_combo"], seed=p.seed + 3,
        bits_pool=p.train_widths(), words_range=p.words_range, require_combo=p.held_out_combo,
    )
    illegal = sampler.sample_illegal(
        space, n=p.counts["test_illegal"], seed=p.seed + 4,
        bits_pool=list(p.product_bits) + p.train_widths()[:64], words_range=p.words_range,
    )
    # val shares the train distribution but is disjoint from every other fixed split.
    reserved = {config_sha(c) for group in (id_cfgs, ood_width, ood_combo, illegal) for c in group}
    val = sampler.sample_configs(
        space, n=p.counts["val"], seed=p.seed + 5,
        bits_pool=p.train_widths(), words_range=p.words_range,
        exclude_combo=p.held_out_combo, seen=reserved,
    )
    return {
        "test_id": id_cfgs,
        "test_ood_width": ood_width,
        "test_ood_combo": ood_combo,
        "test_illegal": illegal,
        "val": val,
    }


def reserved_shas(fixed: dict[str, list[EccConfig]]) -> set[str]:
    return {config_sha(c) for group in fixed.values() for c in group}


def train_configs(
    p: SplitProtocol, space: ParamSpace, reserved: set[str], limit: int | None = None
) -> list[EccConfig]:
    """Train configs: sampled from train widths, excluding the held-out combo and every
    pinned (test/val) config — so train is disjoint from all of them by construction."""
    n = p.counts["train"] if limit is None else min(limit, p.counts["train"])
    return sampler.sample_configs(
        space, n=n, seed=p.seed + 1, bits_pool=p.train_widths(),
        words_range=p.words_range, exclude_combo=p.held_out_combo, seen=reserved,
    )


def materialize_splits(
    p: SplitProtocol,
    space: ParamSpace,
    train_limit: int | None = None,
    per_split_cap: int | None = None,
) -> dict[str, list[EccConfig]]:
    """All splits' configs (fixed regenerated + a train sample). Capped for dev corpora."""
    fixed = _fixed_split_configs(p, space)
    reserved = reserved_shas(fixed)
    train = train_configs(p, space, reserved, limit=train_limit)
    out = {"train": train, **fixed}
    if per_split_cap is not None:
        # stride-sample (not head) so a capped split stays representative across widths
        out = {
            name: cfgs[:: max(1, len(cfgs) // per_split_cap)][:per_split_cap]
            for name, cfgs in out.items()
        }
    return out


@dataclass
class Splits:
    protocol: SplitProtocol
    fixed_shas: dict[str, list[str]]  # split -> config_shas (pinned)

    @property
    def all_test_shas(self) -> set[str]:
        return {s for name, shas in self.fixed_shas.items() if name != "val" for s in shas}


def freeze(p: SplitProtocol, space: ParamSpace, path: Path) -> Splits:
    """Compute the fixed splits, pin their shas, and write splits.lock."""
    fixed = _fixed_split_configs(p, space)
    fixed_shas = {name: [config_sha(c) for c in cfgs] for name, cfgs in fixed.items()}
    lock = {
        "version": LOCK_VERSION,
        "protocol": {
            "seed": p.seed,
            "bits_min": p.bits_min, "bits_max": p.bits_max,
            "words_min": p.words_min, "words_max": p.words_max,
            "product_bits": list(p.product_bits),
            "ood_width_bits": list(p.ood_width_bits),
            "held_out_combo": p.held_out_combo,
            "counts": p.counts,
        },
        "sizes": {name: len(shas) for name, shas in fixed_shas.items()},
        "fixed_shas": fixed_shas,
    }
    path.write_text(json.dumps(lock, sort_keys=True, indent=2) + "\n")
    return Splits(protocol=p, fixed_shas=fixed_shas)


def load(path: Path) -> Splits:
    data = json.loads(path.read_text())
    pr = data["protocol"]
    protocol = SplitProtocol(
        seed=pr["seed"], bits_min=pr["bits_min"], bits_max=pr["bits_max"],
        words_min=pr["words_min"], words_max=pr["words_max"],
        product_bits=tuple(pr["product_bits"]), ood_width_bits=tuple(pr["ood_width_bits"]),
        held_out_combo=pr["held_out_combo"], counts=pr["counts"],
    )
    return Splits(protocol=protocol, fixed_shas=data["fixed_shas"])


def verify(splits: Splits, space: ParamSpace) -> list[str]:
    """Regenerate the fixed splits and confirm they still match the lock. Empty ⇒ intact."""
    problems: list[str] = []
    regenerated = _fixed_split_configs(splits.protocol, space)
    for name, cfgs in regenerated.items():
        got = [config_sha(c) for c in cfgs]
        if got != splits.fixed_shas.get(name):
            problems.append(f"{name}: regenerated shas differ from splits.lock")
    return problems
