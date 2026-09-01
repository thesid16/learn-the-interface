"""Golden-diff (regression) harness (P1.8).

Regenerate every product config and compare byte-for-byte against a committed *reference
snapshot* of ecc-gen's own output. The snapshot is ecc-gen's deterministic output captured
earlier — self-consistent by construction — so this is a no-regression / self-consistency
gate, exercised by a self-diff roundtrip test. Snapshot layout:
``<golden_dir>/<config_sha>/<relative_path>``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .generate import generate_files
from .spec.config import EccConfig, config_sha
from .spec.param_space import ParamSpace


@dataclass(frozen=True)
class Mismatch:
    config_sha: str
    filename: str
    reason: str  # "bytes differ" | "missing in golden" | "extra in golden"


@dataclass
class GoldenReport:
    checked: int = 0
    matched: int = 0
    missing_golden: list[str] = field(default_factory=list)  # config_shas with no golden dir
    mismatches: list[Mismatch] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            self.checked > 0
            and self.matched == self.checked
            and not self.missing_golden
            and not self.mismatches
        )


def load_golden_files(golden_dir: Path, sha: str) -> dict[str, str]:
    base = golden_dir / sha
    if not base.is_dir():
        return {}
    return {
        str(p.relative_to(base)): p.read_text()
        for p in sorted(base.rglob("*"))
        if p.is_file()
    }


def diff_config(
    cfg: EccConfig, space: ParamSpace, golden_dir: Path
) -> tuple[list[Mismatch], bool]:
    """Return (mismatches, golden_missing). Empty mismatches + not missing ⇒ identical."""
    sha = config_sha(cfg)
    generated = generate_files(cfg, space)
    golden = load_golden_files(golden_dir, sha)
    if not golden:
        return [], True
    mismatches: list[Mismatch] = []
    for name in sorted(set(generated) | set(golden)):
        if name not in golden:
            mismatches.append(Mismatch(sha, name, "missing in golden"))
        elif name not in generated:
            mismatches.append(Mismatch(sha, name, "extra in golden"))
        elif generated[name] != golden[name]:
            mismatches.append(Mismatch(sha, name, "bytes differ"))
    return mismatches, False


def run(space: ParamSpace, golden_dir: Path, configs: Iterable[EccConfig]) -> GoldenReport:
    report = GoldenReport()
    for cfg in configs:
        report.checked += 1
        mismatches, missing = diff_config(cfg, space, golden_dir)
        if missing:
            report.missing_golden.append(config_sha(cfg))
        elif not mismatches:
            report.matched += 1
        else:
            report.mismatches.extend(mismatches)
    return report
