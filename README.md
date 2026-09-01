# Learn the Interface, Not the Implementation

A model doesn't need to write the Verilog. It needs to specify it.

That distinction is the whole study. An 8-field configuration takes **69 tokens**
to emit, under essentially any training regime — including none. The flat RTL
that configuration expands into takes up to **44,237**. This repo is the
deterministic generator that performs that expansion, the verification harness
that proves the expansion correct, the experiment that measured both sides of
the gap, and a live demo of all three.

`ecc-gen` builds SECDED (single-error-correcting, double-error-detecting) ECC
memory wrappers — encoder, decoder, and wrapper RTL — from an 8-field config.
It is not a model of a generator; it *is* the generator, and it doubles as the
correctness oracle for everything else in this repo: no model output is scored
except by formal equivalence against what `ecc-gen` itself would have produced.

## The finding

Holding the task, data, and oracle fixed, the study varies two axes independently:

- **Output representation** — four levels, from an 8-field config (`L_cfg`)
  through a parity H-matrix (`L_hmatrix`) and parameterized Verilog (`L_param`)
  up to fully flat RTL (`L_raw`).
- **Training regime** — seven settings, from zero-shot/few-shot in-context
  learning through LoRA/full-parameter SFT, continued-pretraining→SFT, and
  verifier-guided RL, up to a from-scratch model with random initialization.

Representation dominates. Flat RTL hits a hard **output-token wall** — the flat
reference for a 512-bit encoder is 44,237 tokens, and generation truncates
before finishing well below that — while every regime that emits the config
lands at 0.83–1.00 formal-equivalence, *including a model with no training data
and no gradient updates at all* (the deterministic generator does the rest).
A sub-50M from-scratch model reaches 0.887 at roughly **1,600× less energy per
correct design** than the 32B fine-tune that reaches 1.00.

## What's here

| Component | Path | What it is |
|---|---|---|
| **Generator / oracle** | `src/ecc_gen/` | Deterministic SECDED RTL compiler (minimal Hsiao H-matrix, Jinja2 templates). Byte-reproducible: two runs of the same config are identical bytes. Defines correctness — there is nothing external it's trying to match. |
| **Verification harness** | `src/ecc_bench/`, `bench/` | L0 lint → L1 elaborate → L2 exhaustive fault injection → L3 formal equivalence (yosys miter+SAT) → L4 synthesis/area → L5 illegal-config refusal. `bench/` is the standalone releasable scorer. |
| **Data engine** | `src/ecc_data/` | Config sampler, the four-level representation ladder, width-disjoint splits, leakage audit (config-hash + MinHash near-dup). |
| **Training / inference** | `src/ecc_train/` | Every regime in the study: RAG, LoRA/QLoRA, full-SFT, CPT→SFT, verifier-RL, and the from-scratch model (custom BPE + seq2seq + grammar-constrained decoding). |
| **Energy** | `src/ecc_energy/` | NVML-based per-run energy measurement, idle-subtracted. |
| **API** | `src/ecc_api/` | FastAPI backend — imports `ecc_gen`/`ecc_bench` directly, never shells out. |
| **Live demo** | `demo/` | Query the from-scratch models (run locally, CPU, milliseconds) and the fine-tuned baselines side by side. See `demo/README.md`. |
| **Results** | `RESULTS.lock` | Every number in the paper, with its verification level, sample size, and provenance. Nothing is cited that isn't here. |

## Results

**Pass rate by regime × representation** (formal equivalence to the `ecc-gen`
reference; `test_id`, width-disjoint from train). Blank cells are not missing
runs — for `L_raw`/`L_param` they're infeasible by construction (see *Token
wall* below); `L_hmatrix` was deliberately filled once, under training, to
close that gap out.

| Regime | L_raw | L_param | L_hmatrix | L_cfg |
|---|---|---|---|---|
| few-shot (32B, 1-shot ICL) | 0.17 | 0.17 | 0.17 | 0.83 |
| nn-copy (retrieval, no generation) | — | — | — | 0.00 |
| RAG k=3 (32B) | — | — | — | 1.00 |
| LoRA/QLoRA-SFT (32B) | — | — | 0.00 † | 1.00 |
| full-SFT (1.5B) | — | — | — | 0.975 |
| CPT→SFT (1.5B) | — | — | — | 1.00 |
| verifier-RL (1.5B) | — | — | — | 1.00 |
| from-scratch (9.6M, random init) | — | — | — | 0.887 |

† Trained 5 seeds on the one compact representation with no length wall.
Still 0/60 — checked reference-independently, not one emitted matrix is a
valid SECDED code under exhaustive fault injection. The failure is
correctness, not truncation. Full provenance: `RESULTS.lock` → `T2.*`.

**Token wall** — tokens to emit the reference design, by representation:

| Representation | @ 8-bit | @ 512-bit |
|---|---|---|
| `L_cfg` (8-field config) | 69 | 69 |
| `L_hmatrix` (parity matrix) | 141 | 1,161 |
| `L_param` (parameterized Verilog) | 1,264 | 4,060 |
| `L_raw` (flat Verilog) | 1,479 | 44,237 |

The flat reference first exceeds a 4,096-token generation budget at 48 bits
(`RESULTS.lock` → `RQ5.wall_width`) — above that width no model, however
capable, can finish emitting it.

**Energy per correct design** (GPU-isolated NVML counter, idle-subtracted,
n=3, unpinned clocks — see `RESULTS.lock` → `STEP3.energy.option_b` for the
full measurement caveats):

| Model | J / correct design | vs. from-scratch |
|---|---|---|
| from-scratch 10M | 0.50 | 1× |
| MoE 30B-A3B, zero-shot | 947 | ~1,900× |
| dense 32B, QLoRA-SFT (1.00 accuracy) | 814 | ~1,600× |
| dense 32B, zero-shot | 2,159 | ~4,300× |

**Leakage.** Splits are width-disjoint (`configs/splits.lock`, frozen). Exact
config-hash overlap with train is zero on every split — but MinHash near-dup
on the generated RTL *text* runs 0.65–1.00, because templated RTL means
config-disjoint ≠ content-disjoint. `encoder<n>.v`/`decoder<n>.v` depend on
width alone, so there are only ~8 distinct encoders across the entire
3,584-config deployment space. See `RESULTS.lock` → `RQ4.near_dup_range` and
`docs/leakage_report.md`.

## Quickstart

```bash
make setup      # uv sync — creates .venv, installs deps + the project editable
make test       # pytest + hypothesis (property tests on the H-matrix, etc.)
make lint       # ruff + mypy --strict
make determinism  # every config generated twice, byte-identical
make bench      # ecc-bench self-test: the reference must pass its own harness
make demo       # live demo UI -> http://127.0.0.1:8000
```

## Reproducing the numbers

Every number in the paper is recorded in `RESULTS.lock` at the repo root, with
its verification level (`L2`/`L3`/`config_exact`/`energy`), sample size, split,
and a pointer to the source doc under `docs/`. Nothing is cited that isn't in
that file. A clean checkout reproduces:

- **The generator and oracle** — property-tested for every width 8–1024: every
  1-bit error corrected, every 2-bit error detected, no syndrome aliasing, no
  zero/duplicate columns (`make test`).
- **Byte-level determinism** — every configuration regenerates to identical
  bytes across runs, no timestamps/hostnames/unsorted iteration anywhere in the
  emitted artifacts (`make determinism`).
- **The width-disjoint leakage audit** — config-hash intersection and MinHash
  near-duplication per split (`make leakage-report`, needs a generated corpus).

Training/inference runs that need a GPU, a served model, or a generated corpus
are documented in `docs/` (one write-up per experiment row) with the exact
commands used; they're not re-runnable from a laptop checkout alone.

## The demo

`demo/` is a self-contained live demo: type a natural-language memory spec,
pick a model, and watch it produce a config, hand that config to `ecc-gen`,
and get a verified-or-refused verdict back. The from-scratch models
(10M–350M params) run locally on CPU in milliseconds; nothing about them
needs a GPU or a network connection. See `demo/README.md` for details,
including how to point it at larger fine-tuned baselines if you have GPU
infrastructure of your own.

### Model weights

The from-scratch model weights are attached to the
[Releases](../../releases) page of this repository rather than committed
directly (they range 19 MB–679 MB). Fetch them with:

```bash
bash demo/models/download_weights.sh
```

Each model directory also ships its tokenizer (`tokenizer.json`), architecture
and training config (`model_meta.json`), and a human-readable model card
(`MODEL_CARD.md`) — those are small enough to live in git directly.

## Repo layout

```
src/
  ecc_gen/      the reference generator + oracle
  ecc_bench/    L0-L5 verification harness
  ecc_data/     config sampler, representation ladder, splits, leakage audit
  ecc_train/    every training regime in the study
  ecc_energy/   per-run energy measurement
  ecc_api/      FastAPI backend
bench/          standalone releasable verification scorer (own LICENSE/pyproject)
configs/        param_space.yaml (legality rules) + splits.lock (frozen) + experiments/
docs/           one write-up per experiment/ablation, cited from RESULTS.lock
demo/           live demo: server, CLI, from-scratch model artifacts, UI
tests/          pytest + hypothesis property tests
scripts/        figure/plot generation, energy measurement scripts
RESULTS.lock    every number in the paper, with provenance
CONVENTIONS.md  the invariants this codebase is built to hold
```

## License

MIT — see `LICENSE`. `bench/` carries its own copy since it's designed to be
extracted and used standalone.

## Citation

A citation will be added here once the paper is formally published.
