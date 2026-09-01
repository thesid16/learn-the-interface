from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from ecc_gen.codes import hmatrix_for_bits
from ecc_gen.flows import render_ref_model, render_synth
from ecc_gen.spec import EccConfig, ParamSpace


def _cfg(**over: object) -> EccConfig:
    base: dict[str, object] = {
        "words": 128, "bits": 64, "mem_type": "DP", "debug": False,
        "diagnostic": False, "architecture": "basic", "ecc_bypass": False,
        "executable": False,
    }
    base.update(over)
    return EccConfig(**base)


class TestSynth:
    def test_renders_expected(self, space: ParamSpace) -> None:
        v = render_synth(_cfg(bits=64))
        assert "hierarchy -check -top ecc_wrapper" in v
        assert "read_verilog encoder64.v" in v
        assert "read_verilog wrapper.v" in v
        assert "{{" not in v


class TestRefModel:
    def test_renders(self, space: ParamSpace) -> None:
        c = render_ref_model(hmatrix_for_bits(32, space))
        assert "unsigned long long ecc_encode" in c
        assert "SECDED_C_PASS" in c
        assert "{{" not in c

    @pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
    @pytest.mark.parametrize("bits", [8, 10, 32])
    def test_c_model_compiles_and_self_tests(
        self, bits: int, space: ParamSpace, tmp_path: Path
    ) -> None:
        # The emitted C model is a second oracle: it must build and pass its own SECDED sweep.
        (tmp_path / "ref.c").write_text(render_ref_model(hmatrix_for_bits(bits, space)))
        comp = subprocess.run(
            ["cc", "-O1", "-o", "ref", "ref.c"],
            cwd=tmp_path, capture_output=True, text=True, timeout=120,
        )
        assert comp.returncode == 0, comp.stderr
        run = subprocess.run(
            ["./ref"], cwd=tmp_path, capture_output=True, text=True, timeout=120
        )
        assert "SECDED_C_PASS" in run.stdout, run.stdout + run.stderr
