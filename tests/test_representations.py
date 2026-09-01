from __future__ import annotations

import pytest

from ecc_data.representations import LEVELS, emit_all
from ecc_data.tokenizer_study import representation_token_counts
from ecc_gen.spec import EccConfig, ParamSpace


def _cfg(**over: object) -> EccConfig:
    base: dict[str, object] = {
        "words": 1024, "bits": 64, "mem_type": "SP", "debug": False,
        "diagnostic": False, "architecture": "basic", "ecc_bypass": False,
        "executable": False,
    }
    base.update(over)
    return EccConfig(**base)


class TestLadder:
    def test_emit_all_has_four_levels(self, space: ParamSpace) -> None:
        assert set(emit_all(_cfg(), space)) == {level.value for level in LEVELS}

    @pytest.mark.parametrize("bits", [8, 64, 512])
    def test_l_cfg_is_smallest(self, bits: int, space: ParamSpace) -> None:
        d = emit_all(_cfg(bits=bits), space)
        assert len(d["L_cfg"]) < min(len(d["L_hmatrix"]), len(d["L_param"]), len(d["L_raw"]))

    def test_raw_explodes_at_wide_width(self, space: ParamSpace) -> None:
        d = emit_all(_cfg(bits=512), space)
        assert len(d["L_cfg"]) < len(d["L_hmatrix"]) < len(d["L_param"]) < len(d["L_raw"])

    def test_token_ratio_spans_orders_of_magnitude(self, space: ParamSpace) -> None:
        c = representation_token_counts(_cfg(bits=512), space)
        assert c["L_cfg"] < c["L_param"] < c["L_raw"]
        assert c["L_raw"] > 50 * c["L_cfg"]  # the output-token wall (RQ5)
