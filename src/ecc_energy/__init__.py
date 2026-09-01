"""ecc-energy — firmware energy counters (NVML + RAPL), idle baseline, repeats, pinned clocks.

Every run writes an energy.json. GPU via nvmlDeviceGetTotalEnergyConsumption() (mJ counter delta),
CPU+DRAM via /sys/class/powercap/intel-rapl:*/energy_uj deltas, idle baseline subtracted, clocks
pinned. The unit that matters is **J per correct design** (= J/design ÷ formal-equivalence rate).
"""

from __future__ import annotations

from .rig import (
    EnergyMeter,
    EnergyReading,
    idle_baseline,
    measure,
    pin_clocks,
    repeat_measure,
    write_energy_json,
)

__all__ = [
    "EnergyMeter",
    "EnergyReading",
    "idle_baseline",
    "measure",
    "pin_clocks",
    "repeat_measure",
    "write_energy_json",
]
