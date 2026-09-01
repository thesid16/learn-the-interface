"""A-track RTL rows across the representation ladder: for {model} x {L_raw, L_param, L_cfg},
generate on test_id stratified by width, score the final RTL with ecc-bench L0-L2 (and, with
``--l3``, L3 formal equivalence vs the ecc-gen reference), and log energy + token counts per
generation. The raw generation and extracted RTL are saved in each record, so L3 can be re-scored
offline without re-running the model. Emits JSONL records for T2 (regime x representation) and F6
(correctness vs output tokens per width). Runs on aicoe (GPU + verilator/iverilog/yosys).

    ecc-rtl --model <dir|repo> [--levels L_raw,L_param,L_cfg] [--widths 8,32,64,128,257,512]
            [--per-width N] [--cap 4096] [--4bit] [--l3] --out records.jsonl

CRITICAL: a generation that hits --cap is verdict TRUNCATED, never "incorrect" (RQ5). See prompt.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Sequence

import torch

from ecc_bench.formal import formal_equiv
from ecc_bench.verify import verify_secded_rtl
from ecc_data import splits
from ecc_data.representations import Level, emit
from ecc_data.tokenizer_study import representation_token_counts
from ecc_gen.codes import hmatrix_for_bits
from ecc_gen.codes.hmatrix import HMatrix
from ecc_gen.rtl import decoder_module, encoder_module, render_decoder, render_encoder
from ecc_gen.spec import EccConfig, ParamSpace, is_legal

from ..scratch.data import parse_config
from ..scratch.run import measure_energy
from ..sft.run import _extract_json, _lenient_config, load_model
from .prompt import Verdict, build_msgs, classify, extract_rtl


def _configs_at_width(width: int, n: int, pool: Sequence[EccConfig], space: ParamSpace):
    """Prefer real test_id configs at this width; pad with a synthesized legal one if scarce."""
    picked = [c for c in pool if c.bits == width][:n]
    if not picked:
        synth = EccConfig(
            words=256, bits=width, mem_type="SP", debug=False, diagnostic=False,
            architecture="basic", ecc_bypass=False, executable=False,
        )
        if is_legal(synth, space):
            picked = [synth]
    return picked


def _rtl_from_generation(text: str, level: Level, cfg: EccConfig, space: ParamSpace):
    """Turn a raw generation into (encoder_v, decoder_v, verify_h) or None. L_cfg: the model emits a
    config, the ORACLE expands it. L_hmatrix: the model emits the H-matrix, the matrix expander
    rebuilds and renders it (verified against that H-matrix). L_param/L_raw: the model emits the RTL
    directly and we extract the two modules (verified against golden)."""
    if level is Level.L_CFG:
        pred = parse_config(_extract_json(text), space) or _lenient_config(text)
        if pred is None:
            return None
        h = hmatrix_for_bits(pred.bits, space)
        enc = render_encoder(h, encoder_module(pred.bits))
        dec = render_decoder(h, decoder_module(pred.bits))
        return enc, dec, h
    if level is Level.L_HMATRIX:
        try:
            cols = tuple(int(c) for c in json.loads(_extract_json(text))["h_columns"])
            k = cfg.bits
            h = HMatrix(k=k, r=len(cols) - k, columns=cols)  # validates count/structure
            return render_encoder(h, encoder_module(k)), render_decoder(h, decoder_module(k)), h
        except Exception:
            return None  # malformed H-matrix
    got = extract_rtl(text, cfg.bits)
    return (got[0], got[1], hmatrix_for_bits(cfg.bits, space)) if got is not None else None


@torch.no_grad()
def _generate(
    tok: object, model: object, msgs: list[dict[str, str]], cap: int,
    rep_penalty: float = 1.0, no_repeat_ngram: int = 0,
):
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)  # type: ignore[attr-defined]
    ids = tok(prompt, return_tensors="pt").to(model.device)  # type: ignore[operator,attr-defined]
    # greedy (temp=0). rep_penalty / no_repeat_ngram break the repetition loop that causes the
    # 4-bit truncation cascade (option b); harmless in bf16 (option a is already deterministic).
    gk: dict = {"max_new_tokens": cap, "do_sample": False, "pad_token_id": tok.pad_token_id}  # type: ignore[attr-defined]
    if rep_penalty != 1.0:
        gk["repetition_penalty"] = rep_penalty
    if no_repeat_ngram > 0:
        gk["no_repeat_ngram_size"] = no_repeat_ngram
    out = model.generate(**ids, **gk)  # type: ignore[attr-defined]
    gen = out[0][ids.input_ids.shape[1] :]  # type: ignore[attr-defined]
    eos = tok.eos_token_id  # type: ignore[attr-defined]
    truncated = gen.shape[0] >= cap and (eos is None or int(gen[-1].item()) != eos)
    text = tok.decode(gen, skip_special_tokens=True)  # type: ignore[attr-defined]
    return text, int(gen.shape[0]), truncated


def _lora_sft(tok, model, cfgs, space, levels, steps, seed=0):
    """LoRA-SFT the base to emit the target representation — same recipe as the L_cfg SFT row, but
    the target is ``emit(cfg, level)`` (e.g. the H-matrix). No-demo prompt. ``seed`` fixes the data
    order, so different seeds give different adapters (the variance we want to measure)."""
    import random

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:  # bf16 (option a — deterministic decode): enable checkpointing + grads manually
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lcfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    seqs = []
    for cfg in cfgs:
        for level in levels:
            msgs = build_msgs(cfg, space, level, shot=False)
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            full = prompt + emit(cfg, space, level) + tok.eos_token
            ids = tok(full, return_tensors="pt", truncation=True, max_length=2048).input_ids[0]
            seqs.append(ids)
    rng = random.Random(seed)
    model.train()
    for step in range(steps):
        seq = rng.choice(seqs).unsqueeze(0).to(model.device)
        loss = model(seq, labels=seq).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 50 == 0:
            print(f"  sft step {step} loss {loss.item():.4f}", flush=True)
    model.eval()
    return model


def _score_one(
    tok: object, model: object, space: ParamSpace, cfg: EccConfig, level: Level, cap: int,
    shot: bool = True, rep_penalty: float = 1.0, no_repeat_ngram: int = 0, l3: bool = False,
) -> dict:
    msgs = build_msgs(cfg, space, level, shot=shot)
    (text, gen_tokens, truncated), joules, sec = measure_energy(
        lambda: _generate(tok, model, msgs, cap, rep_penalty, no_repeat_ngram)
    )
    rec: dict = {
        "level": level.value, "bits": cfg.bits, "words": cfg.words, "cap": cap,
        "ref_tokens": representation_token_counts(cfg, space)[level.value],
        "gen_tokens": gen_tokens, "truncated": truncated,
        "L0": None, "L1": None, "L2": None, "L3": None, "J": round(joules, 2), "sec": round(sec, 1),
    }
    if truncated:  # RQ5: never scored for correctness — it never finished
        rec["verdict"] = Verdict.TRUNCATED.value
        return rec
    rtl = _rtl_from_generation(text, level, cfg, space)
    rec["gen_text"] = text  # save the raw generation so future re-scoring needs no GPU
    if rtl is None:
        rec["verdict"] = Verdict.MALFORMED.value
        return rec
    rec["enc_v"], rec["dec_v"] = rtl[0], rtl[1]  # the extracted / matrix-derived candidate RTL
    verd = verify_secded_rtl(rtl[0], rtl[1], rtl[2])  # verify-h: golden, or the model's own
    l0, l1, l2 = verd.get("L0_lint"), verd.get("L1_elaborate"), verd.get("L2_faultinj")
    rec["L0"] = None if l0 is None else l0.passed
    rec["L1"] = None if l1 is None else l1.passed
    rec["L2"] = None if l2 is None else l2.passed
    l1_ok, l2_ok = bool(l1 and l1.passed), bool(l2 and l2.passed)
    l3_ok: bool | None = None
    if l3 and level is not Level.L_CFG and l2_ok:
        # L3: prove the emitted encoder AND decoder are logically identical to the ecc-gen
        # reference for this width (yosys miter + SAT). A valid-but-different SECDED code passes
        # L2 but fails here — that gap is the paper's L2-vs-L3 point. (L_cfg is trivial: the oracle
        # expands the predicted config, so L3 reduces to config exact-match, scored elsewhere.)
        gh = hmatrix_for_bits(cfg.bits, space)
        enc_mod, dec_mod = encoder_module(cfg.bits), decoder_module(cfg.bits)
        e = formal_equiv(rtl[0], render_encoder(gh, enc_mod), enc_mod)
        d = formal_equiv(rtl[1], render_decoder(gh, dec_mod), dec_mod)
        l3_ok = bool(e.passed and d.passed)
        rec["L3"] = l3_ok
        rec["L3_detail"] = {"enc": e.detail[:120], "dec": d.detail[:120]}
    rec["verdict"] = classify(False, True, l1_ok, l2_ok, l3_ok).value
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ecc-rtl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", default="L_raw,L_param,L_cfg")
    ap.add_argument("--widths", default="8,32,64,128,257,512")
    ap.add_argument("--per-width", dest="per_width", type=int, default=2)
    ap.add_argument("--cap", type=int, default=4096, help="max_new_tokens = the output budget")
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--lora", action="store_true", help="LoRA-SFT on emit(cfg, level) before eval")
    ap.add_argument("--sft-steps", dest="sft_steps", type=int, default=600)
    ap.add_argument("--sft-n", dest="sft_n", type=int, default=800, help="train configs for SFT")
    ap.add_argument("--seed", type=int, default=0, help="training-data-order seed (vary per run)")
    ap.add_argument("--rep-penalty", dest="rep_penalty", type=float, default=1.0,
                    help="decode repetition_penalty (option b loop-breaker; 1.0 for bf16)")
    ap.add_argument("--no-repeat-ngram", dest="no_repeat_ngram", type=int, default=0)
    ap.add_argument("--l3", action="store_true",
                    help="also score L3 formal equivalence vs the ecc-gen reference (needs yosys)")
    ap.add_argument("--out", required=True, help="JSONL records path")
    args = ap.parse_args(argv)

    # Fail loudly rather than silently mis-scoring: without iverilog, verify_secded_rtl runs no
    # levels and every finished design would look like L1_FAIL. That would corrupt T2. (verilator
    # is optional — L0 lint only; L1/L2 via iverilog/vvp are the functional truth.)
    if not shutil.which("iverilog"):
        print("FATAL: iverilog not on PATH — L1/L2 impossible. Activate the eda env.", flush=True)
        return 3
    if args.l3 and not shutil.which("yosys"):
        print("FATAL: --l3 requested but yosys not on PATH — L3 impossible. Activate the eda env.",
              flush=True)
        return 3

    space = ParamSpace.load()
    protocol = splits.default_protocol(space)
    mats = splits.materialize_splits(protocol, space, train_limit=args.train)
    pool = mats.get("test_id", [])
    widths = [int(w) for w in args.widths.split(",")]
    levels = [Level(lvl) for lvl in args.levels.split(",")]
    tok, model = load_model(args.model, load_4bit=args.four_bit)
    print(f"=== ecc-rtl: {args.model}  cap={args.cap} lora={args.lora} ===", flush=True)

    if args.lora:
        import random

        rng = random.Random(args.seed)
        sft_cfgs = [rng.choice(mats["train"]) for _ in range(args.sft_n)]
        model, tj, ts = measure_energy(
            lambda: _lora_sft(tok, model, sft_cfgs, space, levels, args.sft_steps, args.seed)
        )
        tag = ",".join(v.value for v in levels)
        print(f"LoRA-SFT [{tag}] seed={args.seed} in {ts:.0f}s, {tj:.0f} J", flush=True)

    n = 0
    with open(args.out, "w") as fh:
        for level in levels:
            for w in widths:
                for cfg in _configs_at_width(w, args.per_width, pool, space):
                    rec = _score_one(
                        tok, model, space, cfg, level, args.cap, shot=not args.lora,
                        rep_penalty=args.rep_penalty, no_repeat_ngram=args.no_repeat_ngram,
                        l3=args.l3,
                    )
                    rec["seed"] = args.seed
                    rec["model"] = args.model
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    n += 1
                    print(
                        f"  {level.value:8} bits={w:<4} ref={rec['ref_tokens']:>6} "
                        f"gen={rec['gen_tokens']:>5} {rec['verdict']:10} "
                        f"L2={rec['L2']} L3={rec['L3']} {rec['J']:.0f}J",
                        flush=True,
                    )
    print(f"wrote {n} records -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
