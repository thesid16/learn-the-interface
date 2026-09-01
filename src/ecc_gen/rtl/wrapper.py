"""SECDED memory-wrapper emission (P1.5).

Emits the basic full-word ECC datapath: encode-on-write, decode-on-read, over a
behavioural memory model standing in for a real SRAM macro. `diagnostic` exposes
syndrome/sec/ded; `ecc_bypass` routes raw data around the codec. The bw_wait RMW/wait-state
FSM, `debug`, and `executable` semantics are TODO — deferred wrapper features.
"""

from __future__ import annotations

from typing import TypedDict

from ..spec.config import EccConfig
from ..spec.derived import derived_values
from ..spec.param_space import ParamSpace
from ..templating import env


class Port(TypedDict):
    dir: str
    name: str
    width: int | None


def _ports(k: int, r: int, addr_w: int, diagnostic: bool) -> list[Port]:
    ports: list[Port] = [
        {"dir": "input ", "name": "clk", "width": None},
        {"dir": "input ", "name": "rst_n", "width": None},
        {"dir": "input ", "name": "en", "width": None},
        {"dir": "input ", "name": "we", "width": None},
        {"dir": "input ", "name": "addr", "width": addr_w},
        {"dir": "input ", "name": "wdata", "width": k},
        {"dir": "output", "name": "rdata", "width": k},
    ]
    if diagnostic:
        ports += [
            {"dir": "output", "name": "sec", "width": None},
            {"dir": "output", "name": "ded", "width": None},
            {"dir": "output", "name": "syndrome", "width": r},
        ]
    return ports


def encoder_module(bits: int) -> str:
    return f"ecc_encoder_{bits}"


def decoder_module(bits: int) -> str:
    return f"ecc_decoder_{bits}"


def render_wrapper(cfg: EccConfig, space: ParamSpace, module: str = "ecc_wrapper") -> str:
    dv = derived_values(cfg.bits, cfg.words, space)
    k, r = cfg.bits, dv["check_bits"]
    return env().get_template("wrapper.v.j2").render(
        module=module,
        k=k,
        r=r,
        words=cfg.words,
        stored_width=dv["stored_width"],
        addr_w=dv["addr_width"],
        mem_type=cfg.mem_type,
        architecture=cfg.architecture,
        ecc_bypass=cfg.ecc_bypass,
        diagnostic=cfg.diagnostic,
        debug=cfg.debug,
        executable=cfg.executable,
        encoder_module=encoder_module(k),
        decoder_module=decoder_module(k),
        ports=_ports(k, r, dv["addr_width"], cfg.diagnostic),
    )
