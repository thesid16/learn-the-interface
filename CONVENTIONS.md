# Conventions

## What this repo is
An ECC memory-wrapper compiler (`ecc-gen`) plus a controlled study of how output
representation vs. training regime affects LLM-based hardware generation, plus a
live demo. `ecc-gen` is the reference generator and the oracle — it is not a
reimplementation of anything; it defines correctness. Every engineering artifact
doubles as a research instrument.

## Non-negotiable invariants
1. `ecc-gen` is the oracle. No model output ships or is scored without passing
   `ecc-bench`. If a model and `ecc-gen` disagree, `ecc-gen` is right.
2. Determinism. `ecc-gen` output is byte-reproducible: no timestamps, hostnames,
   unsorted dict iteration, or unseeded randomness in any emitted artifact. Two
   runs of a config = identical bytes. This is what makes dataset labels and the
   internal reference trustworthy. The "golden" is `ecc-gen`'s own deterministic
   output — self-consistent by construction, not derived from any external tool.
3. Data-driven legality. Params + rules live in `configs/param_space.yaml`. Never
   hard-code them; never reimplement them elsewhere — one source of truth.
4. Splits are sacred. `test_id` is never trained on, never used for model
   selection, never inspected until the final run. `splits.lock` is committed and
   never regenerated. Leakage is un-fixable.
5. Every run logs energy → `energy.json` beside its outputs. Energy is only
   publishable from an exclusive, clock-pinned node.
6. RTL is emitted only through Jinja2 templates. No f-string Verilog, ever.
7. The demo never shows unverified RTL. L0–L2 minimum before display;
   formal-equivalence failure → refuse and fall back to `ecc-gen`.
8. Verification runs sandboxed. `ecc-bench` runs EDA tools on model-generated
   Verilog, which can emit `$system(...)`. Container: no network, read-only FS
   except scratch, hard CPU/mem/wall-clock caps, killed on timeout.

## Correctness
- Primary metric: L3 formal equivalence to the `ecc-gen` reference.
- For L_cfg (model emits the 8-field config), correctness reduces to exact-match
  on the config, so equivalence is trivial. L3 does real work only on L_raw /
  L_param / L_hmatrix (model emits RTL directly). Spend the L3 effort there.
- Byte-reproducibility (the determinism harness) is a separate gate, for
  `ecc-gen` itself.

## Layout
`configs/param_space.yaml` · `docs/SPEC.md` · `docs/OPEN_QUESTIONS.md` ·
`src/ecc_gen/` · `src/ecc_bench/` · `src/ecc_data/` · `src/ecc_train/` ·
`src/ecc_energy/` · `src/ecc_api/` · `bench/` · `demo/`

## Commands
```
make setup / test / lint
make determinism      — every config twice, zero bytes differ
make data             — generate corpus (parallel)
make leakage-report   — config-hash intersection + MinHash near-dup per split
make bench            — ecc-bench self-test
make demo             — live demo UI on localhost
```

## Conventions
Python 3.11+, uv, ruff, mypy --strict, pytest + hypothesis.
Backend FastAPI, imports `ecc_gen` + `ecc_bench` directly — never shells out to the
CLI, never duplicates validation across a language boundary.
`H`-matrix module gets property-based tests: for every width 8..1024, every 1-bit
error corrected, every 2-bit detected, no syndrome aliasing, no zero/dup columns.
Experiments in `configs/experiments/*.yaml`, results in
`results/<exp>/{outputs,verdicts.json,energy.json}`, final numbers in
`RESULTS.lock`.

## Definition of done (any change)
Tests pass; ruff + mypy --strict clean; `make determinism` zero-diff; if
data/models touched → `splits.lock` unchanged + `energy.json` written.

## Things that will bite you
- `encoder<n>.v` / `decoder<n>.v` depend on `bits` ALONE — only ~8 unique encoders
  across all deployment configs. "Held-out config" ≠ "held-out RTL". Split by
  WIDTH for any generalization claim.
- Output-token limits, not context windows, bound raw-RTL generation. A 512-bit
  flat encoder is thousands of XOR terms (~44k tokens). That's the token wall,
  and it's the central finding of the study this repo supports.
- `ecc-gen` IS the reference. There is no external tool to match; minimal Hsiao
  SECDED defines correctness.
- The fine-tune rows use open-weight models only — proprietary API-only models
  can't be fine-tuned or self-hosted this way. Re-check the open coder
  leaderboard before starting a new training run.
