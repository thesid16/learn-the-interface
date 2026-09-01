"""Natural-language spec synthesiser (P2.4) — the deterministic template core.

Turns a config into varied English specs across sentence frames and per-field phrasings
(formality/terseness). Deterministic per (config, variant). The paraphrase-via-local-model
augmentation (a local model, never an external API) runs on the aicoe server and is a
separate step layered on top of these.
"""

from __future__ import annotations

import random

from ecc_gen.spec import EccConfig, config_sha

_MEM = {
    "SP": ["single-port", "an SP", "a single-port"],
    "DP": ["dual-port", "a DP", "a dual-port"],
    "DPREG": ["dual-port registered", "a DPREG", "a registered dual-port"],
}
_WIDTH = ["{b}-bit", "{b} bit wide", "a {b}-bit data word", "data width {b}"]
_DEPTH = ["{w} words deep", "a {w}-word", "{w} entries", "depth {w}"]
_ECC = [
    "SECDED ECC",
    "single-error-correct double-error-detect protection",
    "Hamming SECDED",
    "SEC-DED error correction",
]
_FRAMES = [
    "Generate a {width} {mem} memory with {ecc}, {depth}{opts}.",
    "I need {mem} RAM, {width}, {depth}, protected by {ecc}{opts}.",
    "Please create a {mem} {width} SRAM ({depth}) using {ecc}{opts}.",
    "{mem}, {width}, {depth}. Add {ecc}{opts}.",
    "Build an ECC memory wrapper: {mem}, {width}, {depth}, {ecc}{opts}.",
    "Spec: {mem} memory, {width}, {depth}, {ecc}{opts}.",
]
_OPT = {
    "bw_wait": ["byte-write wait states", "fast byte-write (bw_wait)"],
    "diagnostic": ["diagnostic reporting", "syndrome/error diagnostics"],
    "debug": ["debug support", "a debug interface"],
    "ecc_bypass": ["an ECC bypass path", "bypassable ECC"],
    "executable": ["an executable C reference model", "a C co-sim model"],
}


def _seed(cfg: EccConfig, variant: int) -> int:
    return int(config_sha(cfg)[:8], 16) ^ (variant * 0x9E3779B1)


def _opts_phrase(cfg: EccConfig, rng: random.Random) -> str:
    active = []
    if cfg.architecture == "bw_wait":
        active.append(rng.choice(_OPT["bw_wait"]))
    for flag in ("diagnostic", "debug", "ecc_bypass", "executable"):
        if getattr(cfg, flag):
            active.append(rng.choice(_OPT[flag]))
    if not active:
        return ""
    if len(active) == 1:
        return f", with {active[0]}"
    return f", with {', '.join(active[:-1])} and {active[-1]}"


def synth_nl(cfg: EccConfig, variant: int = 0) -> str:
    rng = random.Random(_seed(cfg, variant))
    frame = rng.choice(_FRAMES)
    return frame.format(
        width=rng.choice(_WIDTH).format(b=cfg.bits),
        depth=rng.choice(_DEPTH).format(w=cfg.words),
        mem=rng.choice(_MEM[cfg.mem_type]),
        ecc=rng.choice(_ECC),
        opts=_opts_phrase(cfg, rng),
    )


def nl_variants(cfg: EccConfig, n: int, start: int = 0) -> list[str]:
    """Up to ``n`` distinct deterministic NL specs for one config."""
    seen: set[str] = set()
    out: list[str] = []
    variant = start
    while len(out) < n and variant < start + n * 20:
        text = synth_nl(cfg, variant)
        if text not in seen:
            seen.add(text)
            out.append(text)
        variant += 1
    return out
