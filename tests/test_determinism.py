from __future__ import annotations

from ecc_gen import determinism
from ecc_gen.determinism import is_deterministic, iter_product_configs
from ecc_gen.spec import EccConfig, ParamSpace


def test_product_grid_has_3584_legal_configs(space: ParamSpace) -> None:
    assert sum(1 for _ in iter_product_configs(space)) == 3584


def test_sampled_grid_is_byte_deterministic(space: ParamSpace) -> None:
    configs = list(iter_product_configs(space))
    sample = configs[::200]  # a spread across widths, mem types, options
    report = determinism.run(space, sample)
    assert report.ok
    assert report.checked == len(sample)
    assert report.nondeterministic == []


def test_executable_and_diagnostic_config_is_deterministic(space: ParamSpace) -> None:
    cfg = EccConfig(
        words=128, bits=32, mem_type="SP", debug=True, diagnostic=True,
        architecture="basic", ecc_bypass=False, executable=True,
    )
    assert is_deterministic(cfg, space)
