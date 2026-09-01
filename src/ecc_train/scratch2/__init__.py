"""Lifted from-scratch DSL model (B2-B4): config-aware BPE + seq2seq + grammar-constrained
decoding. Torch code (tok/model/decode/run) runs on aicoe; serialize/data are torch-free."""

from __future__ import annotations
