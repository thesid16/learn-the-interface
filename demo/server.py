"""ECC demo server — FastAPI over the from-scratch models + the aicoe big models.

    make demo         # -> http://127.0.0.1:8000

Flow per query: a model proposes an 8-field config (local CPU, or aicoe over SSH),
the reference generator expands it, and the oracle verifies the RTL (L1 elaborate +
L2 fault injection) before it is shown. The big models fall back to their measured
card if aicoe is unreachable, so the demo never hard-fails on the network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from ecc_gen.spec import EccConfig, ParamSpace

from .infer_local import get_local_model
from .infer_remote import RemoteUnavailableError, aicoe_reachable, remote_infer
from .pipeline import expand_and_verify
from .registry import all_entries, find

SPACE = ParamSpace.load()
FIELDS = tuple(SPACE.field_order)
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="ECC Demo", version="1.0")

EXAMPLE_SPECS = [
    "Generate a 32-bit single-port memory with SECDED ECC, 128 words deep.",
    "I need a dual-port RAM, 64 bit wide, depth 1024, protected by Hamming SECDED, "
    "with debug support.",
    "Build an ECC memory wrapper: single-port, 8-bit, 256 entries, SEC-DED, with "
    "byte-write wait states and diagnostics.",
    "Spec: dual-port registered memory, 128-bit, 2048 words, SECDED error correction.",
    "single-port, 16 bit wide, 512 words, Hamming SECDED, with an ECC bypass path.",
]


class InferIn(BaseModel):
    spec: str
    model_id: str
    grammar: bool = True


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "aicoe": aicoe_reachable()}


@app.get("/api/examples")
def examples() -> dict[str, Any]:
    return {"examples": EXAMPLE_SPECS}


@app.get("/api/models")
def models() -> dict[str, Any]:
    ents = all_entries()
    return {
        "local": [{k: v for k, v in e.items() if k != "meta"} | {"meta": e.get("meta")}
                  for e in ents["local"]],
        "remote": ents["remote"],
        "measured_only": ents["measured_only"],
        "fields": list(FIELDS),
        "aicoe": aicoe_reachable(),
    }


def _finish(cfg: EccConfig | None, base: dict[str, Any]) -> dict[str, Any]:
    """Attach the config -> RTL -> verify result to an inference response."""
    if cfg is None:
        return {**base, "config": None, "verified": None,
                "message": "the model produced a structurally-invalid config"}
    pipe = expand_and_verify(cfg)
    return {**base, **pipe, "verified": pipe.get("verdict", {}).get("passed", False)}


@app.post("/api/infer")
def infer(inp: InferIn) -> dict[str, Any]:
    entry = find(inp.model_id)
    if entry is None:
        return {"error": f"unknown model '{inp.model_id}'"}

    if entry.get("kind") == "local":
        lm = get_local_model(entry["artifact"])
        res = lm.infer(inp.spec, grammar=inp.grammar)
        base = {
            "model_id": entry["id"], "model_label": entry["label"],
            "params_m": entry["params_m"], "source": "local (this CPU)",
            "raw_values": res["raw_values"], "latency_ms": res["latency_ms"],
            "n_src_tokens": res["n_src_tokens"], "grammar": res["grammar"],
            "measured": entry.get("measured", {}),
        }
        return _finish(res["config"], base)

    # remote (aicoe) — best effort, measured fallback
    try:
        rem = remote_infer(entry, inp.spec)
    except RemoteUnavailableError as e:
        return {
            "model_id": entry["id"], "model_label": entry["label"],
            "params_m": entry["params_m"], "source": "measured (aicoe unavailable)",
            "config": None, "verified": None, "measured": entry.get("measured", {}),
            "message": f"aicoe did not answer ({str(e)[:120]}). Showing the measured card.",
        }
    cfg = None
    if rem.get("config"):
        try:
            cfg = EccConfig(**{f: rem["config"][f] for f in FIELDS})
        except Exception:
            cfg = None
    base = {
        "model_id": entry["id"], "model_label": entry["label"],
        "params_m": entry["params_m"], "source": "aicoe GPU (live)",
        "raw_values": rem.get("values"), "latency_ms": rem.get("gen_ms"),
        "loaded_s": rem.get("loaded_s"), "round_trip_ms": rem.get("round_trip_ms"),
        "measured": entry.get("measured", {}),
    }
    return _finish(cfg, base)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


def main() -> None:  # pragma: no cover
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":  # pragma: no cover
    main()
