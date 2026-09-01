from __future__ import annotations

from pathlib import Path

from ecc_gen import golden
from ecc_gen.generate import generate_files
from ecc_gen.spec import EccConfig, ParamSpace, config_sha


def _cfg(**over: object) -> EccConfig:
    base: dict[str, object] = {
        "words": 128, "bits": 64, "mem_type": "DP", "debug": False,
        "diagnostic": False, "architecture": "basic", "ecc_bypass": False,
        "executable": False,
    }
    base.update(over)
    return EccConfig(**base)


def _write_golden(space: ParamSpace, cfg: EccConfig, root: Path) -> None:
    """Materialise a config's fileset as a golden entry: root/<sha>/<name>."""
    sha = config_sha(cfg)
    for name, content in generate_files(cfg, space).items():
        dest = root / sha / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)


class TestGoldenHarness:
    def test_self_golden_is_100_percent(self, space: ParamSpace, tmp_path: Path) -> None:
        cfgs = [
            _cfg(bits=8, executable=True),
            _cfg(bits=32, mem_type="SP", architecture="bw_wait"),
            _cfg(bits=64, diagnostic=True),
        ]
        for cfg in cfgs:
            _write_golden(space, cfg, tmp_path)
        report = golden.run(space, tmp_path, iter(cfgs))
        assert report.ok
        assert report.matched == len(cfgs)

    def test_detects_a_byte_mismatch(self, space: ParamSpace, tmp_path: Path) -> None:
        cfg = _cfg(bits=8)
        _write_golden(space, cfg, tmp_path)
        (tmp_path / config_sha(cfg) / "wrapper.v").write_text("// tampered\n")
        report = golden.run(space, tmp_path, iter([cfg]))
        assert not report.ok
        assert any(
            m.filename == "wrapper.v" and m.reason == "bytes differ"
            for m in report.mismatches
        )

    def test_reports_missing_golden(self, space: ParamSpace, tmp_path: Path) -> None:
        cfg = _cfg(bits=9)
        report = golden.run(space, tmp_path, iter([cfg]))  # nothing written
        assert config_sha(cfg) in report.missing_golden
        assert not report.ok
