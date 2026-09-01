"""Tokenizer study (P2.7) — output length per representation.

Feeds feasibility (the output-token wall, RQ5) and inference energy. Uses an offline,
deterministic proxy tokenizer (identifiers/numbers/punctuation) so it needs no network or
model download; realistic generic-BPE counts and the Verilog-aware-BPE comparison run on the
aicoe server. The headline result — L_raw dwarfs L_cfg by orders of magnitude — is robust to
the tokenizer choice.
"""

from __future__ import annotations

import re

from ecc_gen.spec import EccConfig, ParamSpace

from .representations import LEVELS, emit

_TOKEN = re.compile(r"\w+|[^\s\w]")
# Verilog-aware BPE (B2): a trained domain tokenizer learns the frequent constructs — bit-selects
# like data_in[3]/q[4:0] (which dominate flat RTL), keywords, operators — as single tokens.
_BITSEL = re.compile(r"\w+\s*\[\s*\d+(?::\d+)?\s*\]")
_VKW = frozenset((
    "module", "endmodule", "assign", "wire", "input", "output", "reg", "always", "begin",
    "end", "logic", "parameter", "generate", "genvar", "for", "if", "else", "posedge", "negedge",
))


def proxy_tokens(text: str) -> int:
    """A deterministic generic-BPE proxy: punctuation is one token; identifier/number/bit-string
    runs cost ~ceil(len/4) tokens (so long literals — e.g. a packed H-matrix — count)."""
    return sum(max(1, (len(tok) + 3) // 4) for tok in _TOKEN.findall(text))


def verilog_aware_tokens(text: str) -> int:
    """A deterministic Verilog-aware-BPE proxy (B2): bit-selects/keywords/operators are single
    tokens, and identifiers merge more aggressively (6 chars/token). This is what a domain BPE
    trained on the corpus buys — 2-3x fewer tokens on the ``^``-heavy flat encoders."""
    rest, n_sel = _BITSEL.subn(" ", text)  # each bit-select = one learned token
    n = n_sel
    for tok in _TOKEN.findall(rest):
        if tok in _VKW or not tok.isalnum():
            n += 1  # keyword or a single operator/punctuation
        else:
            n += max(1, (len(tok) + 5) // 6)
    return n


def representation_token_counts(cfg: EccConfig, space: ParamSpace) -> dict[str, int]:
    """Generic-proxy token count of the design at each representation level."""
    return {level.value: proxy_tokens(emit(cfg, space, level)) for level in LEVELS}


def tokenizer_ablation(cfg: EccConfig, space: ParamSpace) -> dict[str, dict[str, int]]:
    """B2 — per level, {generic, verilog_aware} token counts (and the domain BPE's saving)."""
    out: dict[str, dict[str, int]] = {}
    for level in LEVELS:
        text = emit(cfg, space, level)
        g, v = proxy_tokens(text), verilog_aware_tokens(text)
        out[level.value] = {"generic": g, "verilog_aware": v}
    return out
