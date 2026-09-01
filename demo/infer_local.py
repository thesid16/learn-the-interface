"""Local CPU inference for the from-scratch models — loads an exported artifact.

Loads `weights.pt` (fp16 -> fp32), `tokenizer.json`, and `model_meta.json` from an
artifact directory and runs the grammar-constrained decoder on the CPU. No GPU, no
network: this is the "a tiny model that runs on a laptop" half of the demo.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from ecc_gen.spec import ParamSpace
from ecc_train.scratch2.decode import constrained_decode, free_decode
from ecc_train.scratch2.model import S2SConfig, Seq2Seq
from ecc_train.scratch2.serialize import deserialize
from ecc_train.scratch2.tok import Vocab

_SPACE = ParamSpace.load()


class LocalModel:
    """One loaded from-scratch model, ready for CPU inference."""

    def __init__(self, artifact_dir: str | Path) -> None:
        d = Path(artifact_dir)
        self.dir = d
        self.meta: dict[str, Any] = json.loads((d / "model_meta.json").read_text())
        self.vocab = Vocab(Tokenizer.from_file(str(d / "tokenizer.json")))
        cfg = S2SConfig(
            vocab_size=self.vocab.size,
            d_model=self.meta["d_model"], n_head=self.meta["n_head"],
            enc_layers=self.meta["enc_layers"], dec_layers=self.meta["dec_layers"],
            max_len=self.meta["max_len"],
        )
        model = Seq2Seq(cfg)
        state = torch.load(d / "weights.pt", map_location="cpu")
        model.load_state_dict({k: v.float() for k, v in state.items()})
        model.eval()
        self.model = model

    @torch.no_grad()
    def infer(self, spec: str, *, grammar: bool = True) -> dict[str, Any]:
        """spec text -> {raw_values, config (EccConfig|None), latency_ms, tokens}."""
        t0 = time.perf_counter()
        src = self.vocab.src_ids(spec)
        decode = constrained_decode if grammar else free_decode
        values = decode(self.model, self.vocab, _SPACE, src, "cpu")
        cfg = deserialize(values, _SPACE)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "raw_values": values,
            "config": cfg,
            "latency_ms": round(dt_ms, 1),
            "n_src_tokens": len(src),
            "grammar": grammar,
        }


_CACHE: dict[str, LocalModel] = {}


def get_local_model(artifact_dir: str | Path) -> LocalModel:
    """Load (and cache) a model so repeated queries don't re-read the weights."""
    key = str(Path(artifact_dir).resolve())
    if key not in _CACHE:
        _CACHE[key] = LocalModel(artifact_dir)
    return _CACHE[key]
