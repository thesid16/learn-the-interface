"""The energy rig (Phase 5). Firmware energy counters, not power polling.

- **GPU**: ``nvmlDeviceGetTotalEnergyConsumption`` — a millijoule counter integrated in firmware;
  we take the delta across a run (no 10 Hz sampling error, the flaw in most ML-energy papers).
- **CPU + DRAM**: ``/sys/class/powercap/intel-rapl:*/energy_uj`` package + dram deltas, with
  wraparound handling.
- **Idle baseline** subtracted; **repeats** with mean ± std; **clocks pinned** for reproducibility.

Reports J/design and — the unit that matters — **J per *correct* design** (J/design ÷ pass-rate).
Everything guards on availability: off-box (no NVML/RAPL) it returns wall-time only, marking the
components ``None`` rather than raising — so the same code runs on the Mac for tests.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import TypeVar

T = TypeVar("T")


@dataclass
class EnergyReading:
    wall_s: float
    gpu_j: float | None = None
    cpu_j: float | None = None
    dram_j: float | None = None

    @property
    def total_j(self) -> float | None:
        parts = [p for p in (self.gpu_j, self.cpu_j, self.dram_j) if p is not None]
        return sum(parts) if parts else None

    def minus_idle(self, idle: EnergyReading, wall_s: float) -> EnergyReading:
        """Subtract the idle draw scaled to this run's wall time (marginal energy)."""
        def sub(a: float | None, b: float | None) -> float | None:
            if a is None or b is None or idle.wall_s <= 0:
                return a
            return max(0.0, a - b * wall_s / idle.wall_s)
        return EnergyReading(wall_s, sub(self.gpu_j, idle.gpu_j),
                             sub(self.cpu_j, idle.cpu_j), sub(self.dram_j, idle.dram_j))


def _nvml_energy_mj(index: int) -> float | None:
    try:
        import pynvml  # type: ignore[import-not-found]
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(index)
        return float(pynvml.nvmlDeviceGetTotalEnergyConsumption(h))
    except Exception:
        return None


def _rapl_paths() -> dict[str, str]:
    """Map {package|dram: energy_uj path} from the powercap tree (Intel RAPL)."""
    out: dict[str, str] = {}
    for d in glob.glob("/sys/class/powercap/intel-rapl:*"):
        name_f, energy_f = Path(d) / "name", Path(d) / "energy_uj"
        if not energy_f.exists():
            continue
        try:
            name = name_f.read_text().strip()
        except OSError:
            continue
        if name.startswith("package") and "package" not in out:
            out["package"] = str(energy_f)
        elif name == "dram":
            out["dram"] = str(energy_f)
    return out


def _read_uj(path: str) -> float | None:
    try:
        return float(Path(path).read_text().strip())
    except OSError:
        return None


class EnergyMeter:
    """Context manager: snapshots firmware counters on enter/exit; ``.reading`` after exit."""

    def __init__(self, gpu_index: int = 0) -> None:
        self.gpu_index = gpu_index
        self.reading: EnergyReading | None = None

    def __enter__(self) -> EnergyMeter:
        self._rapl = _rapl_paths()
        self._t0 = time.perf_counter()
        self._g0 = _nvml_energy_mj(self.gpu_index)
        self._r0 = {k: _read_uj(v) for k, v in self._rapl.items()}
        return self

    def __exit__(self, *exc: object) -> None:
        wall = time.perf_counter() - self._t0
        g1 = _nvml_energy_mj(self.gpu_index)
        gpu_j = (g1 - self._g0) / 1e3 if (g1 is not None and self._g0 is not None) else None

        def rapl_delta(key: str) -> float | None:
            a, b = self._r0.get(key), _read_uj(self._rapl.get(key, ""))
            if a is None or b is None:
                return None
            return (b - a if b >= a else b) / 1e6  # naive wraparound: ignore the wrapped interval
        self.reading = EnergyReading(wall, gpu_j, rapl_delta("package"), rapl_delta("dram"))


def measure(fn: Callable[[], T], gpu_index: int = 0) -> tuple[T, EnergyReading]:
    with EnergyMeter(gpu_index) as m:
        result = fn()
    assert m.reading is not None
    return result, m.reading


def idle_baseline(seconds: float = 5.0, gpu_index: int = 0) -> EnergyReading:
    with EnergyMeter(gpu_index) as m:
        time.sleep(seconds)
    assert m.reading is not None
    return m.reading


def repeat_measure(
    fn: Callable[[], T], repeats: int = 3, gpu_index: int = 0, idle: EnergyReading | None = None
) -> tuple[T, dict[str, float]]:
    """Run ``fn`` ``repeats`` times; return (last result, {mean/std of total_j, wall_s})."""
    result: T | None = None
    totals: list[float] = []
    walls: list[float] = []
    for _ in range(repeats):
        result, r = measure(fn, gpu_index)
        if idle is not None:
            r = r.minus_idle(idle, r.wall_s)
        walls.append(r.wall_s)
        if r.total_j is not None:
            totals.append(r.total_j)
    summary = {
        "repeats": float(repeats),
        "wall_s_mean": mean(walls),
        "wall_s_std": pstdev(walls) if len(walls) > 1 else 0.0,
        "j_mean": mean(totals) if totals else float("nan"),
        "j_std": pstdev(totals) if len(totals) > 1 else 0.0,
    }
    return result, summary  # type: ignore[return-value]


def pin_clocks(gpu_index: int = 0, gfx_mhz: int | None = None, mem_mhz: int | None = None) -> str:
    """Kill DVFS variance: persistence mode + locked clocks. Returns what was applied (document it).
    No-op (returns a note) if nvidia-smi is absent. Requires privileges on the real box."""
    if not _has_nvidia_smi():
        return "nvidia-smi unavailable — clocks not pinned (off-box)"
    cmds = [["nvidia-smi", "-i", str(gpu_index), "-pm", "1"]]
    if gfx_mhz:
        cmds.append(["nvidia-smi", "-i", str(gpu_index), f"-lgc={gfx_mhz},{gfx_mhz}"])
    if mem_mhz:
        cmds.append(["nvidia-smi", "-i", str(gpu_index), f"-lmc={mem_mhz},{mem_mhz}"])
    applied = []
    for c in cmds:
        rc = subprocess.run(c, capture_output=True, text=True).returncode
        applied.append(f"{' '.join(c[3:])}={'ok' if rc == 0 else 'fail'}")
    return f"gpu{gpu_index}: " + ", ".join(applied)


def _has_nvidia_smi() -> bool:
    from shutil import which
    return which("nvidia-smi") is not None


def write_energy_json(path: str, run: str, summary: dict[str, float], pass_rate: float) -> None:
    """The per-run energy.json every training/inference run must drop (CONVENTIONS.md invariant 5)."""
    j_mean = summary.get("j_mean", float("nan"))
    payload = {
        "run": run,
        "clocks": pin_clocks() if _has_nvidia_smi() else "unpinned",
        "energy": summary,
        "pass_rate": pass_rate,
        "j_per_design": j_mean,
        "j_per_correct_design": (j_mean / pass_rate) if pass_rate > 0 else float("inf"),
        "host": os.uname().nodename if hasattr(os, "uname") else "unknown",
    }
    Path(path).write_text(json.dumps(payload, indent=2, default=lambda o: asdict(o)))
