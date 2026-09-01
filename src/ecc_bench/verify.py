"""SECDED RTL verification — L0 lint, L1 elaborate, L2 fault-injection sim (Phase 5 core).

Scores a *candidate* encoder+decoder (e.g. model-generated Verilog) against the SECDED
contract: it must lint, elaborate, and pass the self-checking testbench (every 1-bit error
corrected, every 2-bit error detected). This is the acceptance gate for the tool rewrite,
the validator for every training example, and the scorer for the L_raw model rows.

Tool use is guarded by availability: L1/L2 need iverilog+vvp; L0 needs verilator. L3 formal
equivalence vs golden (yosys) and L4 synth/PPA run on the aicoe `eda` env — added next.

Sandboxing note (CONVENTIONS.md invariant 8): EDA tools run on model-generated Verilog, which can
emit ``$system(...)``. This runs each tool in a fresh scratch dir with a hard wall-clock
timeout; the production path (scoring untrusted model output at scale) additionally wraps
this in a no-network, read-only-FS container.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from ecc_gen.codes.hmatrix import HMatrix
from ecc_gen.rtl import decoder_module, encoder_module, render_testbench


@dataclass(frozen=True)
class LevelResult:
    level: str
    passed: bool
    detail: str


@dataclass
class Verdict:
    levels: list[LevelResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.levels) and all(level.passed for level in self.levels)

    def get(self, level: str) -> LevelResult | None:
        return next((level_r for level_r in self.levels if level_r.level == level), None)


def _run(cmd: list[str], cwd: Path, timeout: int = 120) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s"
    return proc.returncode, proc.stdout, proc.stderr


def verify_secded_rtl(
    encoder_v: str, decoder_v: str, h: HMatrix, *, run_lint: bool = True
) -> Verdict:
    """Run L0-L2 on a candidate encoder/decoder. The modules must be named for width ``h.k``."""
    verdict = Verdict()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "enc.v").write_text(encoder_v)
        (work / "dec.v").write_text(decoder_v)
        (work / "tb.v").write_text(render_testbench(h))
        srcs = ["enc.v", "dec.v"]

        if run_lint and shutil.which("verilator"):
            rc, out, err = _run(["verilator", "--lint-only", "-Wno-fatal", *srcs], work)
            verdict.levels.append(LevelResult("L0_lint", rc == 0, (err or out)[:300].strip()))

        if not shutil.which("iverilog"):
            return verdict
        rc, out, err = _run(["iverilog", "-g2012", "-o", "tb.vvp", "tb.v", *srcs], work)
        verdict.levels.append(LevelResult("L1_elaborate", rc == 0, err[:300].strip()))
        if rc != 0:
            return verdict

        rc, out, err = _run(["vvp", "tb.vvp"], work)
        passed = "SECDED_TB_PASS" in out and "FAIL" not in out
        detail = "SECDED_TB_PASS" if passed else (out[-300:] + err[-100:]).strip()
        verdict.levels.append(LevelResult("L2_faultinj", passed, detail))
    return verdict


def module_names(bits: int) -> tuple[str, str]:
    """The (encoder, decoder) module names a candidate must use for a given width."""
    return encoder_module(bits), decoder_module(bits)
