from __future__ import annotations

from ecc_energy import EnergyReading, measure, repeat_measure, write_energy_json


def test_measure_returns_result_and_walltime() -> None:
    (out, reading) = measure(lambda: sum(range(1000)))
    assert out == sum(range(1000))
    assert reading.wall_s >= 0.0
    # off-box (no NVML/RAPL) the components are None but the meter still works
    assert reading.gpu_j is None or reading.gpu_j >= 0.0


def test_total_j_none_when_no_counters() -> None:
    assert EnergyReading(wall_s=1.0).total_j is None
    assert EnergyReading(wall_s=1.0, gpu_j=10.0, dram_j=2.0).total_j == 12.0


def test_idle_subtraction_is_marginal() -> None:
    run = EnergyReading(wall_s=2.0, gpu_j=100.0, cpu_j=20.0)
    idle = EnergyReading(wall_s=1.0, gpu_j=10.0, cpu_j=5.0)
    marg = run.minus_idle(idle, wall_s=2.0)  # idle draw over 2s = 20 gpu, 10 cpu
    assert abs(marg.gpu_j - 80.0) < 1e-9
    assert abs(marg.cpu_j - 10.0) < 1e-9


def test_repeat_measure_summary_shape() -> None:
    _, summ = repeat_measure(lambda: 42, repeats=3)
    assert summ["repeats"] == 3.0
    assert summ["wall_s_mean"] >= 0.0 and summ["wall_s_std"] >= 0.0


def test_energy_json_has_j_per_correct(tmp_path) -> None:
    import json
    p = tmp_path / "energy.json"
    write_energy_json(str(p), "smoke", {"j_mean": 100.0}, pass_rate=0.5)
    d = json.loads(p.read_text())
    assert d["j_per_correct_design"] == 200.0  # 100 / 0.5
    assert d["run"] == "smoke"
