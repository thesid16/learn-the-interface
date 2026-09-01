from __future__ import annotations

from ecc_data.tokenizer_study import (
    proxy_tokens,
    tokenizer_ablation,
    verilog_aware_tokens,
)
from ecc_gen.spec import EccConfig, ParamSpace

SPACE = ParamSpace.load()


def _cfg(bits: int) -> EccConfig:
    return EccConfig(
        words=256, bits=bits, mem_type="SP", debug=False, diagnostic=False,
        architecture="basic", ecc_bypass=False, executable=False,
    )


def test_verilog_aware_collapses_bitselects() -> None:
    # a bit-select is one token for the domain BPE, several for the generic proxy
    assert verilog_aware_tokens("data_in[3]") == 1
    assert proxy_tokens("data_in[3]") > verilog_aware_tokens("data_in[3]")


def test_domain_bpe_saves_most_on_flat_raw() -> None:
    ab = tokenizer_ablation(_cfg(512), SPACE)
    raw, cfg = ab["L_raw"], ab["L_cfg"]
    # 2-3x saving on L_raw (operator-heavy), negligible on the ~1-line L_cfg
    assert raw["generic"] / raw["verilog_aware"] > 1.8
    assert cfg["generic"] / cfg["verilog_aware"] < 1.5


def test_saving_grows_with_width() -> None:
    def ratio(bits: int) -> float:
        r = tokenizer_ablation(_cfg(bits), SPACE)["L_raw"]
        return r["generic"] / r["verilog_aware"]
    assert ratio(512) > ratio(8)  # more expansion -> more for the domain BPE to merge
