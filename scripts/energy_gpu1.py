"""Option-B energy rig: GPU1-ISOLATED NVML energy counter + RAPL, idle-subtracted, n>=3 repeats.

Fixes the contamination in the default `measure_energy` (which sums energy over ALL GPUs, so it
includes GPU0's long-running foreign job). Here we read ONLY physical GPU1 via
`EnergyMeter(gpu_index=1)`, subtract a GPU1 idle baseline (which also captures the steady shared-CPU
draw of the foreign job, removed via RAPL idle subtraction), repeat >=3x for mean+/-std, and log the
observed SM clock. NOT clock-pinned (no root) -- honest Option B.

Run on aicoe with CUDA_VISIBLE_DEVICES=1 (model -> physical GPU1 = cuda:0; NVML index 1 = same GPU).

    CUDA_VISIBLE_DEVICES=1 python scripts/energy_gpu1.py --n 40 --repeats 3 --idle 300
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import torch

from ecc_data import splits
from ecc_energy.rig import idle_baseline, repeat_measure
from ecc_gen.spec import ParamSpace
from ecc_train.sft.run import build_pairs, load_model

GPU = 1  # PHYSICAL GPU1 (NVML index). Model runs here via CUDA_VISIBLE_DEVICES=1 -> torch cuda:0.

# headline L_cfg models: (name, model_key, test_id pass_rate for J/correct, load opts)
M32 = "/home/rohit/.cache/modelscope/models/Qwen--Qwen2.5-Coder-32B-Instruct/snapshots/master"
MOE = "/home/rohit/.cache/modelscope/models/Qwen--Qwen3-Coder-30B-A3B-Instruct/snapshots/master"


def _prompt_for(tok: object, nl: str) -> str:
    from ecc_train.sft.run import _prompt
    return _prompt(tok, nl)


def sm_clock() -> str:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits", "-i", "1"],
            capture_output=True, text=True, timeout=10,
        )
        return r.stdout.strip()
    except Exception:
        return "?"


def make_gen(tok: object, model: object, specs: list) -> object:
    """Return a closure that generates a config for every spec (config-generation inference)."""
    prompts = [_prompt_for(tok, build_pairs([c], nl_per=1)[0][0]) for c in specs]

    @torch.no_grad()
    def run() -> None:
        for p in prompts:
            ids = tok(p, return_tensors="pt").to(model.device)  # type: ignore[operator,attr-defined]
            pad = tok.pad_token_id  # type: ignore[attr-defined]
            gk = {"max_new_tokens": 100, "do_sample": False, "pad_token_id": pad}
            model.generate(**ids, **gk)  # type: ignore[attr-defined]
    return run


def measure_one(name, path, specs, pass_rate, out, repeats, idle, four_bit=False, lora=False):
    print(f"[{time.strftime('%H:%M:%S')}] === {name} (4bit={four_bit} lora={lora}) ===", flush=True)
    tok, model = load_model(path, load_4bit=four_bit)
    if lora:
        from ecc_train.sft.run import train_lora
        sp = ParamSpace.load()
        mats = splits.materialize_splits(splits.default_protocol(sp), sp, train_limit=2000)
        model = train_lora(tok, model, build_pairs(mats["train"], nl_per=1), 600)
    gen = make_gen(tok, model, specs)
    gen_warm = make_gen(tok, model, specs[:2])
    gen_warm()  # warmup (kernel autotune, caches) — excluded from measurement
    clk = sm_clock()
    _, s = repeat_measure(gen, repeats=repeats, gpu_index=GPU, idle=idle)
    n = len(specs)
    jd = s["j_mean"] / n if s["j_mean"] == s["j_mean"] else float("nan")  # nan-safe
    jc = jd / pass_rate if pass_rate > 0 else float("inf")
    rec = {
        "model": name, "n_designs": n, "repeats": repeats,
        "gpu": "physical GPU1 (NVML idx 1)", "exclusive": "gpu1_isolated", "clocks_pinned": False,
        "sm_clock_mhz": clk,
        "j_per_design": round(jd, 3), "j_per_correct": round(jc, 2), "pass_rate": pass_rate,
        "j_run_mean": round(s["j_mean"], 1), "j_run_std": round(s["j_std"], 1),
        "wall_s_mean": round(s["wall_s_mean"], 2), "wall_s_std": round(s["wall_s_std"], 2),
    }
    print(f"  RESULT {json.dumps(rec)}", flush=True)
    (Path(out) / f"{name}.json").write_text(json.dumps(rec, indent=2))
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="designs generated per measurement")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--idle", type=float, default=300.0, help="idle-baseline seconds on GPU1")
    ap.add_argument("--out", default="results/energy_b")
    args = ap.parse_args()

    space = ParamSpace.load()
    mats = splits.materialize_splits(splits.default_protocol(space), space, train_limit=2000)
    pool = mats["val"]  # energy is split-independent; use val (never test_id) for the input specs
    specs = pool[:: max(1, len(pool) // args.n)][: args.n]
    Path(args.out).mkdir(parents=True, exist_ok=True)

    print(f"[{time.strftime('%H:%M:%S')}] idle baseline {args.idle}s on physical GPU{GPU} "
          f"(clock now {sm_clock()} MHz)...", flush=True)
    idle = idle_baseline(seconds=args.idle, gpu_index=GPU)
    print(f"  idle: gpu_j={idle.gpu_j} cpu_j={idle.cpu_j} dram_j={idle.dram_j} "
          f"over {idle.wall_s:.0f}s", flush=True)

    plan = [
        ("dense_zeroshot_32B_4bit", M32, 0.44, dict(four_bit=True)),
        ("dense_qlora_32B_4bit",   M32, 1.00, dict(four_bit=True, lora=True)),
        ("moe_zeroshot_30B",       MOE, 0.36, dict(four_bit=False)),
    ]
    results = []
    for name, path, pr, opts in plan:
        try:
            results.append(measure_one(name, path, specs, pr, args.out, args.repeats, idle, **opts))
        except Exception as e:  # one model failing must not lose the others
            print(f"  {name} FAILED: {type(e).__name__}: {e}", flush=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"[{time.strftime('%H:%M:%S')}] DONE. {len(results)} models -> {args.out}/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
