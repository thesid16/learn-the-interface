"""ECC Workbench backend (UI-v1) — FastAPI over the oracle + the study.

Imports ecc_gen + ecc_bench + ecc_data directly — never shells out, never re-implements legality
across the language boundary (CONVENTIONS.md). The config form is the UI (D5). Endpoints: validate
(is_legal), generate (config -> RTL, L0-L2 verified before returning; invariant 7 — RTL is returned
only *with* its verdict, illegal is refused not repaired), ladder (the four representations' output
lengths + the token wall, computed live), and models (the measured roster — accuracy vs energy).

Live LLM inference runs on the aicoe GPUs (torch); this box is torch-free, so the model board shows
each model's *measured* result rather than re-running it — the oracle and the ladder are live.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from ecc_bench.verify import verify_secded_rtl
from ecc_data.tokenizer_study import representation_token_counts
from ecc_gen.codes import hmatrix_for_bits
from ecc_gen.rtl import (
    decoder_module,
    encoder_module,
    render_decoder,
    render_encoder,
    render_wrapper,
)
from ecc_gen.spec import EccConfig, ParamSpace, is_legal

SPACE = ParamSpace.load()
WEB = Path(__file__).resolve().parents[2] / "web"
app = FastAPI(title="ECC Workbench", version="1.0-v1")

# The measured roster (docs/*.md, results/). accuracy = config-exact (structured) / L2-pass (RTL)
# on test_id; j_correct = J per correct design. repr is the output representation the model emits.
ROSTER = [
    {"name": "from-scratch 10M", "regime": "from-scratch", "repr": "L_cfg", "params_m": 9.6,
     "acc": 0.887, "j_correct": 5.5, "note": "the DSL model — J/correct-optimal, runs on CPU"},
    {"name": "from-scratch 350M", "regime": "from-scratch", "repr": "L_cfg", "params_m": 354.0,
     "acc": 0.825, "j_correct": 23.9, "note": "no accuracy gain over 10M, 4x the energy"},
    {"name": "full-SFT 1.5B", "regime": "full-SFT", "repr": "L_cfg", "params_m": 1500,
     "acc": 0.975, "j_correct": 133, "note": "full fine-tune of a small base"},
    {"name": "verifier-RL 1.5B", "regime": "verifier-RL", "repr": "L_cfg", "params_m": 1500,
     "acc": 1.0, "j_correct": 285, "note": "bootstrapped 0.25->1.0 from the oracle reward alone"},
    {"name": "QLoRA 32B", "regime": "LoRA-SFT", "repr": "L_cfg", "params_m": 32000,
     "acc": 1.0, "j_correct": 858, "note": "perfect but ~156x the 10M's energy per design"},
    {"name": "RAG k=3 32B", "regime": "RAG", "repr": "L_cfg", "params_m": 32000,
     "acc": 1.0, "j_correct": 1755, "note": "retrieval helps only once you let it generate"},
    {"name": "nn-copy", "regime": "nn-copy", "repr": "L_cfg", "params_m": 0.05,
     "acc": 0.0, "j_correct": None, "note": "copying can't emit a held-out design"},
    {"name": "few-shot 32B", "regime": "few-shot", "repr": "L_cfg", "params_m": 32000,
     "acc": 0.83, "j_correct": 1580, "note": "config is short enough to get right"},
    {"name": "few-shot 32B", "regime": "few-shot", "repr": "L_hmatrix", "params_m": 32000,
     "acc": 0.17, "j_correct": 90698, "note": "must emit the exact H-matrix — mostly fails"},
    {"name": "LoRA-SFT 32B (n=5)", "regime": "LoRA-SFT", "repr": "L_hmatrix", "params_m": 32000,
     "acc": 0.18, "j_correct": 55980, "note": "0.18+-0.22 — training does NOT reliably learn it"},
    {"name": "few-shot 32B", "regime": "few-shot", "repr": "L_param", "params_m": 32000,
     "acc": 0.17, "j_correct": 128305, "note": "model rambles past the cap -> truncates"},
    {"name": "few-shot 32B", "regime": "few-shot", "repr": "L_raw", "params_m": 32000,
     "acc": 0.17, "j_correct": 114235, "note": "flat Verilog hits the output-token wall"},
]


class ConfigIn(BaseModel):
    words: int
    bits: int
    mem_type: str
    debug: bool
    diagnostic: bool
    architecture: str
    ecc_bypass: bool
    executable: bool


def _cfg(c: ConfigIn) -> EccConfig:
    try:
        return EccConfig(**c.model_dump())
    except Exception as e:  # malformed types etc.
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.get("/api/space")
def space() -> dict[str, object]:
    """Form metadata: the product option lists + the disputed legality rule. is_legal is truth."""
    return {
        "bits": [8, 9, 10, 32, 64, 128, 257, 512],
        "words": [79, 128, 256, 1024, 2048, 4096, 8192],
        "mem_type": ["SP", "DP", "DPREG"],
        "architecture": ["basic", "bw_wait"],
        "bool_params": list(SPACE.bool_params),
        "rule": "bw_wait requires SP (a byte write is read-modify-write; SP needs a wait state)",
    }


@app.post("/api/validate")
def validate(c: ConfigIn) -> dict[str, object]:
    return {"legal": is_legal(_cfg(c), SPACE)}


@app.post("/api/generate")
def generate(c: ConfigIn) -> dict[str, object]:
    cfg = _cfg(c)
    if not is_legal(cfg, SPACE):
        # refuse — never silently repair an illegal request (L5)
        raise HTTPException(status_code=400, detail="Illegal config — refused.")
    h = hmatrix_for_bits(cfg.bits, SPACE)
    enc = render_encoder(h, encoder_module(cfg.bits))
    dec = render_decoder(h, decoder_module(cfg.bits))
    wrap = render_wrapper(cfg, SPACE)
    verd = verify_secded_rtl(enc, dec, h)  # invariant 7: verify BEFORE returning
    return {
        "encoder": enc,
        "decoder": dec,
        "wrapper": wrap,
        "verdict": {
            "passed": verd.passed,
            "levels": [
                {"level": lr.level, "passed": lr.passed, "detail": lr.detail} for lr in verd.levels
            ],
        },
    }


@app.post("/api/ladder")
def ladder(c: ConfigIn) -> dict[str, object]:
    """The four representations' output lengths for this config + the token wall (live, torch-free).
    Same design, four output languages spanning orders of magnitude — RQ5's spine, interactive."""
    cfg = _cfg(c)
    counts = representation_token_counts(cfg, SPACE)
    cap = 4096
    order = ["L_cfg", "L_hmatrix", "L_param", "L_raw"]
    labels = {
        "L_cfg": "8-field config", "L_hmatrix": "config + H-matrix",
        "L_param": "parameterised Verilog", "L_raw": "flat expanded Verilog",
    }
    return {
        "cap": cap,
        "rungs": [
            {"level": lv, "label": labels[lv], "tokens": counts[lv], "feasible": counts[lv] <= cap}
            for lv in order
        ],
    }


@app.get("/api/models")
def models() -> dict[str, object]:
    """The measured model roster (accuracy vs energy) — the study's F3/T2, for the model board."""
    note = ("accuracy = config-exact/L2-pass on test_id; j_correct = J per correct design. "
            "Live inference runs on aicoe; these are the committed measurements.")
    return {"baseline_note": note, "roster": ROSTER}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (WEB / "index.html").read_text(encoding="utf-8")


def main() -> None:  # pragma: no cover
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":  # pragma: no cover
    main()
