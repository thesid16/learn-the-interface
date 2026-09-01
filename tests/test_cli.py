from __future__ import annotations

from pathlib import Path

from ecc_gen.cli import main


def test_generate_writes_fileset(tmp_path: Path) -> None:
    rc = main(
        ["generate", "--words", "128", "--bits", "32", "--mem-type", "DP", "--out", str(tmp_path)]
    )
    assert rc == 0
    assert (tmp_path / "encoder32.v").exists()
    assert (tmp_path / "wrapper.v").exists()
    assert (tmp_path / "synth" / "synth.ys").exists()
    assert (tmp_path / "manifest.json").exists()


def test_generate_with_executable_emits_c(tmp_path: Path) -> None:
    rc = main(
        ["generate", "--words", "128", "--bits", "8", "--mem-type", "SP",
         "--executable", "--out", str(tmp_path)]
    )
    assert rc == 0
    assert (tmp_path / "ref_model.c").exists()


def test_generate_refuses_illegal(tmp_path: Path) -> None:
    rc = main(
        ["generate", "--words", "128", "--bits", "64", "--mem-type", "DP",
         "--architecture", "bw_wait", "--out", str(tmp_path)]
    )
    assert rc == 1
    assert not (tmp_path / "wrapper.v").exists()


def test_validate_legal_and_illegal() -> None:
    assert main(["validate", "--words", "128", "--bits", "64", "--mem-type", "DP"]) == 0
    assert main(
        ["validate", "--words", "128", "--bits", "64", "--mem-type", "DP",
         "--architecture", "bw_wait"]
    ) == 1


def test_determinism_sample_ok() -> None:
    assert main(["determinism", "--sample", "8"]) == 0


def test_golden_diff_missing_dir_returns_2(tmp_path: Path) -> None:
    assert main(["golden-diff", "--golden", str(tmp_path / "nope")]) == 2
