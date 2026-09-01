# ecc-bench — a SECDED RTL verification benchmark

The releasable scorer behind the paper. It judges whether candidate Verilog (e.g. model-generated)
*is* a correct SECDED ECC encoder/decoder, at six levels of rigour:

| level | check | tool |
|---|---|---|
| L0 | lint | verilator |
| L1 | elaborate | iverilog |
| L2 | **fault injection** — every 1-bit error corrected, every 2-bit error detected | iverilog + vvp |
| L3 | **formal equivalence vs the golden**, all inputs | yosys (miter + SAT) |
| L4 | synthesis + area (cell-count) delta | yosys |
| L5 | illegal-config **refusal** | pure Python |

L2 proves it *behaves* like SECDED on a self-checking testbench; **L3 proves it is logically
identical to the oracle** — the paper's primary correctness metric.

## Use

```bash
# self-test: the golden reference must pass its own harness
python run_bench.py --bits 64

# score a candidate
python run_bench.py --bits 64 --candidate my_enc.v,my_dec.v
```

Uses the repo's **`ecc_gen`** generator (in `../src`, added to `sys.path` by `run_bench.py`) for the
reference RTL, and, per level, `verilator` / `iverilog`+`vvp` / `yosys`. Levels whose tool is absent
are reported as skipped, so a partial toolchain still runs L1–L2.

## Sandboxing

L1–L4 execute EDA tools on *untrusted* Verilog (a model can emit `$system(...)`). Each tool runs in a
fresh scratch dir under a hard wall-clock timeout; the at-scale path additionally wraps this in a
no-network, read-only-FS container. See `src/ecc_bench/verify.py`.
