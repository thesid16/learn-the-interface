"""L3 formal equivalence vs golden + L4 synthesis/area — the yosys half of ecc-bench (Phase 5).

L2 (fault-injection sim) proves a candidate *behaves* like SECDED; L3 proves it is **logically
identical to the golden** for every input, via a yosys miter + SAT. That is the paper's primary
correctness metric: formal equivalence, not a sampled testbench.
L4 synthesises both and reports the cell-count (area) delta.

Both guard on yosys availability (returns a skipped LevelResult if absent), like verify.py's L0/L1.
Runs on the aicoe `eda` env; yosys is not in the Mac toolchain.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from ecc_bench.verify import LevelResult


def _yosys(script: str, cwd: Path, timeout: int = 180) -> tuple[int, str, str]:
    try:
        # NB: no -q — quiet mode suppresses the `stat` summary and the sat SUCCESS line we parse
        p = subprocess.run(
            ["yosys", "-p", script], cwd=cwd,
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s"
    return p.returncode, p.stdout, p.stderr


def formal_equiv(candidate_v: str, golden_v: str, module: str, timeout: int = 180) -> LevelResult:
    """L3 — prove candidate ``module`` ≡ golden ``module`` for ALL inputs (combinational miter+SAT).

    Both files declare a module of the same name; we rename them apart, build an equivalence miter,
    and ask SAT to prove the difference signal is unsatisfiable. Pass ⇔ logically identical.
    """
    if not shutil.which("yosys"):
        return LevelResult("L3_formal", False, "yosys unavailable (skipped)")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "gold.v").write_text(golden_v)
        (work / "cand.v").write_text(candidate_v)
        # after `rename gold`, the original module name is free, so the candidate loads cleanly
        # under it and is renamed apart — no design stash needed. miter -equiv builds a `trigger`
        # that is 1 iff the two differ; SAT proving trigger==0 for all inputs = equivalent.
        script = (
            "read_verilog gold.v; "
            f"rename {module} gold; "
            "read_verilog cand.v; "
            f"rename {module} cand; "
            "miter -equiv -flatten gold cand miter; "
            "hierarchy -top miter; "
            "sat -verify -prove trigger 0 miter"
        )
        rc, out, err = _yosys(script, work, timeout)
    proved = rc == 0 and "SUCCESS" in out
    detail = "equivalent" if proved else (err or out)[-300:].strip()
    return LevelResult("L3_formal", proved, detail)


def synth_area(candidate_v: str, golden_v: str, module: str, timeout: int = 180) -> LevelResult:
    """L4 — synthesise both to a generic gate library and report the area (cell-count) delta.

    Absent a foundry liberty on the open box, cell count is the portable area proxy; a
    commercial flow (DC + a foundry library) would give ground-truth PPA. Detail carries
    ``cand=.. gold=.. dArea=..``.
    """
    if not shutil.which("yosys"):
        return LevelResult("L4_area", False, "yosys unavailable (skipped)")

    def cells(src: str, name: str) -> int | None:
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / f"{name}.v").write_text(src)
            rc, out, _ = _yosys(
                f"read_verilog {name}.v; synth -top {module}; stat", work, timeout
            )
            if rc != 0:
                return None
            # yosys `stat` prints a bare "<N> cells" summary line (not "Number of cells:")
            for line in out.splitlines():
                s = line.split()
                if len(s) == 2 and s[1] == "cells" and s[0].isdigit():
                    return int(s[0])
        return None

    c, g = cells(candidate_v, "cand"), cells(golden_v, "gold")
    if c is None or g is None:
        return LevelResult("L4_area", False, "synthesis failed")
    delta = c - g
    return LevelResult("L4_area", True, f"cand={c} gold={g} dArea={delta:+d}")
