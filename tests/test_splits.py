from __future__ import annotations

from pathlib import Path

from ecc_data import splits
from ecc_gen.spec import ParamSpace, config_sha


class TestProtocol:
    def test_train_widths_exclude_product_and_ood(self, space: ParamSpace) -> None:
        p = splits.default_protocol(space)
        train = set(p.train_widths())
        assert train.isdisjoint(set(p.product_bits))
        assert train.isdisjoint(set(p.ood_width_bits))
        assert 16 in train  # a legal, non-product training width exists


class TestFreezeVerify:
    def test_roundtrip_and_test_id_size(self, space: ParamSpace, tmp_path: Path) -> None:
        p = splits.default_protocol(space)
        lock = tmp_path / "splits.lock"
        frozen = splits.freeze(p, space, lock)
        loaded = splits.load(lock)
        assert loaded.fixed_shas == frozen.fixed_shas
        assert splits.verify(loaded, space) == []
        assert len(frozen.fixed_shas["test_id"]) == 3584  # the product grid

    def test_train_is_disjoint_and_width_disjoint(self, space: ParamSpace) -> None:
        p = splits.default_protocol(space)
        mats = splits.materialize_splits(p, space, train_limit=300)
        train_shas = {config_sha(c) for c in mats["train"]}
        for name, cfgs in mats.items():
            if name == "train":
                continue
            assert train_shas.isdisjoint({config_sha(c) for c in cfgs}), name
        # The leakage-critical property: no training config sits at a product/OOD width.
        train_bits = {c.bits for c in mats["train"]}
        assert train_bits.isdisjoint(set(p.product_bits) | set(p.ood_width_bits))
