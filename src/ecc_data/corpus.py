"""Corpus builder (P2.2).

Turns configs into corpus examples and writes JSONL per split. Each example carries the
config, all four representations, NL specs, and a verdict; repair (P2.6) and
underspecification (P2.5) task variants are derived alongside. Every label comes from the
verified oracle. The full 200k run happens on aicoe (`make data` / `ecc-data build`); this
is used here for a bounded dev corpus.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ecc_gen.generate import generate_rtl
from ecc_gen.spec import EccConfig, ParamSpace, canonical_config, config_sha

from .mutate import mutate_design
from .nl import nl_variants
from .representations import emit_all
from .underspec import underspecify


def build_example(
    cfg: EccConfig, space: ParamSpace, split: str, *, nl_n: int = 2
) -> dict[str, object]:
    reprs = emit_all(cfg, space)
    return {
        "config_sha": config_sha(cfg),
        "config": canonical_config(cfg),
        "split": split,
        "representations": reprs,
        "nl": nl_variants(cfg, nl_n),
        "verdict": {"oracle": "generated", "levels": sorted(reprs)},
    }


def build_repair_example(cfg: EccConfig, space: ParamSpace, seed: int) -> dict[str, object] | None:
    mutation = mutate_design(generate_rtl(cfg, space), seed)
    if mutation is None:
        return None
    return {"task": "repair", "config_sha": config_sha(cfg), **mutation}


def build_underspec_example(cfg: EccConfig, n_drop: int, variant: int) -> dict[str, object]:
    return {
        "task": "underspecified",
        "config_sha": config_sha(cfg),
        **underspecify(cfg, n_drop, variant),
    }


def _write_jsonl(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


@dataclass
class CorpusStats:
    counts: dict[str, int] = field(default_factory=dict)


def build_corpus(
    space: ParamSpace,
    split_configs: dict[str, list[EccConfig]],
    out_dir: Path,
    *,
    nl_n: int = 2,
    repair_per_split: int = 0,
    underspec_per_split: int = 0,
) -> CorpusStats:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = CorpusStats()
    for split, cfgs in split_configs.items():
        rows = [build_example(c, space, split, nl_n=nl_n) for c in cfgs]
        _write_jsonl(out_dir / f"{split}.jsonl", rows)
        stats.counts[split] = len(rows)
        if split == "test_illegal":
            continue  # repair/underspec need a legal design
        if repair_per_split:
            repairs = [
                ex
                for i, c in enumerate(cfgs[:repair_per_split])
                if (ex := build_repair_example(c, space, i)) is not None
            ]
            if repairs:
                _write_jsonl(out_dir / f"{split}.repair.jsonl", repairs)
                stats.counts[f"{split}.repair"] = len(repairs)
        if underspec_per_split:
            us = [
                build_underspec_example(c, (i % 3) + 1, i)
                for i, c in enumerate(cfgs[:underspec_per_split])
            ]
            _write_jsonl(out_dir / f"{split}.underspec.jsonl", us)
            stats.counts[f"{split}.underspec"] = len(us)
    return stats
