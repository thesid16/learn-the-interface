from __future__ import annotations

from pathlib import Path

from ecc_data.cli import main


def test_splits_freeze_and_verify(tmp_path: Path) -> None:
    lock = tmp_path / "splits.lock"
    assert main(["splits", "--lock", str(lock)]) == 0
    assert lock.exists()
    assert main(["splits", "--lock", str(lock), "--verify"]) == 0


def test_build_small_corpus(tmp_path: Path) -> None:
    out = tmp_path / "corpus"
    rc = main(
        ["build", "--out", str(out), "--train", "20", "--cap", "10",
         "--repair", "5", "--underspec", "5"]
    )
    assert rc == 0
    assert (out / "train.jsonl").exists()
    assert (out / "test_id.jsonl").exists()
    assert (out / "test_illegal.jsonl").exists()


def test_leakage_reports_zero_overlap() -> None:
    assert main(["leakage", "--train", "50", "--cap", "30"]) == 0


def test_tokens_runs() -> None:
    assert main(["tokens"]) == 0
