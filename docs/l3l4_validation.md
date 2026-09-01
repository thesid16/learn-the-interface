# L3 formal equivalence + L4 synthesis/area — validation

**Date:** 2026-07-15 · aicoe `eda` env · yosys 0.67.

`ecc_bench/formal.py` proves a candidate encoder is **logically identical to the golden for every
input** (yosys miter + SAT), and reports the synthesized gate-count (area) delta.

| bits | L3 equiv(gold, gold) | L4 cells (cand=gold) | dArea | L3 equiv(broken, gold) |
|--:|:--|--:|--:|:--|
| 8 | ✓ proven | 17 | +0 | ✗ rejected |
| 64 | ✓ proven | 183 | +0 | ✗ rejected |
| 128 | ✓ proven | 420 | +0 | ✗ rejected |
| 512 | ✓ proven | 2002 | +0 | ✗ rejected |

L3 **proves** the golden encoder equivalent to itself (SAT finds no counterexample) and **rejects** a
variant with one XOR term altered. L4 synthesizes to a gate netlist (2002 cells at 512-bit) with a zero
area delta for the identical design. This is the paper's primary correctness metric (D2) — formal
equivalence, not a sampled testbench.

The earlier failures were harness bugs, not logic: a wrong yosys invocation (`design -stash` +
`-tempinduct`), a stat-line parse that expected `Number of cells:` (yosys prints `<N> cells`), and
`-q` (quiet) suppressing the very output being parsed. All fixed; L0-L5 now run end to end.
