"""aicoe-side single-query inference for the big models (runs on the GPU box).

Loads a base coder model and does few-shot NL-spec -> JSON-config generation, then
emits one JSON line the Mac reads back:  {"values": [...8...], "config": {...},
"legal": bool, "gen_ms": float, "model": "...", "loaded_s": float}.

    echo "32-bit single-port SECDED, 128 words" | \
      .venv/bin/python -m demo.aicoe_infer --model Qwen/Qwen2.5-Coder-1.5B-Instruct --stdin

Blackwell-safe: single-GPU device_map={'':0}, eager attention; 4-bit for >=7B.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

from ecc_data.nl import synth_nl
from ecc_gen.spec import EccConfig, ParamSpace, is_legal

SPACE = ParamSpace.load()
FIELDS = tuple(SPACE.field_order)

# Mostly plain (no options) so the model defaults features OFF; one option-bearing shot
# teaches the mapping. Base few-shot models over-copy whatever the shots contain.
_EXAMPLE_CFGS = [
    dict(words=128, bits=32, mem_type="SP", debug=False, diagnostic=False,
         architecture="basic", ecc_bypass=False, executable=False),
    dict(words=1024, bits=64, mem_type="DP", debug=False, diagnostic=False,
         architecture="basic", ecc_bypass=False, executable=False),
    dict(words=512, bits=128, mem_type="DPREG", debug=False, diagnostic=False,
         architecture="basic", ecc_bypass=False, executable=False),
    dict(words=256, bits=16, mem_type="SP", debug=True, diagnostic=True,
         architecture="basic", ecc_bypass=False, executable=False),
]


def _cfg_json(d: dict) -> str:
    return json.dumps({f: d[f] for f in FIELDS})


def build_messages(spec: str) -> list[dict[str, str]]:
    sys_msg = (
        "You translate a natural-language memory spec into an ECC memory-wrapper "
        "configuration. Output ONLY a JSON object with exactly these keys: "
        + ", ".join(FIELDS) + ". words and bits are integers copied from the spec; "
        "mem_type in [SP,DP,DPREG]; architecture in [basic,bw_wait]; debug, diagnostic, "
        "ecc_bypass, executable are booleans. Set the four booleans to false and architecture "
        "to basic UNLESS the spec explicitly asks for that feature. bw_wait (byte-write wait "
        "states) is only valid with single-port (SP)."
    )
    shots = []
    for d in _EXAMPLE_CFGS:
        cfg = EccConfig(**d)
        shots.append(f"Spec: {synth_nl(cfg, 0)}\nJSON: {_cfg_json(d)}")
    user = "\n\n".join(shots) + f"\n\nSpec: {spec}\nJSON:"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]


def parse_config(text: str) -> EccConfig | None:
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        raw = json.loads(m.group(0))
    except Exception:
        return None
    data: dict[str, object] = {}
    for f in FIELDS:
        if f not in raw:
            return None
        kind = SPACE.param_type(f)
        v = raw[f]
        if kind == "int":
            try:
                data[f] = int(v)
            except Exception:
                return None
        elif kind == "enum":
            data[f] = str(v)
        else:
            data[f] = bool(v) if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
    try:
        return EccConfig(**data)
    except Exception:
        return None


def _resolve_path(model: str) -> str:
    """Resolve a ModelScope id or cache root to the actual snapshot dir (offline first).

    The cache stores files under ``<Org>--<Model>/snapshots/<rev>/`` — pointing transformers
    at the top dir finds no tokenizer.json and misfires. This descends to the snapshot.
    """
    from pathlib import Path

    p = Path(model)
    if p.is_absolute():
        snaps = p / "snapshots"
        if snaps.is_dir():
            subs = sorted(snaps.iterdir())
            if subs:
                return str(subs[0])
        return model
    root = Path.home() / ".cache" / "modelscope" / "models" / model.replace("/", "--")
    snaps = root / "snapshots"
    if snaps.is_dir():
        subs = sorted(snaps.iterdir())
        if subs:
            return str(subs[0])
    from modelscope import snapshot_download  # last resort (may hit the network)

    return snapshot_download(model)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="demo.aicoe_infer")
    ap.add_argument("--model", required=True, help="ModelScope/HF id or local path")
    ap.add_argument("--style", default="fewshot")
    ap.add_argument("--spec", default=None)
    ap.add_argument("--stdin", action="store_true")
    ap.add_argument("--max-new", dest="max_new", type=int, default=96)
    args = ap.parse_args(argv)

    spec = sys.stdin.read().strip() if args.stdin else (args.spec or "")
    if not spec:
        print(json.dumps({"error": "empty spec"}))
        return 2

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    path = _resolve_path(args.model)
    try:
        tok = AutoTokenizer.from_pretrained(path)
    except Exception:  # a cache dir without tokenizer.json -> slow tokenizer directly
        tok = AutoTokenizer.from_pretrained(path, use_fast=False)
    load_4bit = any(s in args.model for s in ("32B", "30B", "70B"))
    kwargs: dict[str, object] = {"device_map": {"": 0}, "attn_implementation": "eager"}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    model.eval()
    loaded_s = round(time.perf_counter() - t0, 1)

    prompt = tok.apply_chat_template(
        build_messages(spec), tokenize=False, add_generation_prompt=True
    )
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    g0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    gen_ms = round((time.perf_counter() - g0) * 1000.0, 1)
    text = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    cfg = parse_config(text)
    if cfg is None:
        print(json.dumps({"values": None, "config": None, "legal": False,
                          "gen_ms": gen_ms, "loaded_s": loaded_s, "model": args.model,
                          "raw": text[:200]}))
        return 0
    values = [(("1" if getattr(cfg, f) else "0") if isinstance(getattr(cfg, f), bool)
               else str(getattr(cfg, f))) for f in FIELDS]
    print(json.dumps({
        "values": values,
        "config": {f: getattr(cfg, f) for f in FIELDS},
        "legal": is_legal(cfg, SPACE),
        "gen_ms": gen_ms, "loaded_s": loaded_s, "model": args.model,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
