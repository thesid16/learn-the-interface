# Open Questions

Living tracker for `ecc-gen`'s remaining design decisions. Each carries a **default** the
code already assumes, so work is unblocked; resolving a question is a YAML/flag edit, not a
refactor.

**Framing note.** `ecc-gen` is *the reference generator* — it defines correctness. Questions
that were once about matching a legacy external tool, or about publication sign-off, are
resolved by that reframing: there is nothing external to match, and the whole repo is
releasable. Those are marked **RESOLVED (reframed)** below and kept only for provenance.

**Legend — Status:** `DEFAULTED` (assumed default, live in code) · `OPEN` (a real design
choice still to lock) · `RESOLVED`.

## Design decisions (define `ecc-gen`'s behaviour)

| # | Question | Decision / default in code | Status |
|---|---|---|---|
| **D-1** | `bw_wait ⇒ SP`, or `⇒ ¬SP`? | **SP-only → 3,584 valid** (R2). Our design choice: SECDED byte-write is a read-modify-write, and a single-port memory needs a wait state for it. A test pins both counts (3,584 / 4,480); the flip stays a one-line YAML edit. | **RESOLVED** |
| **D-2** | `check_bits` formula? | **Minimal SECDED** — smallest `r` with `2^(r-1) ≥ bits + r` (minimal Hsiao). No over-provisioning (9/10/257 → 5/5/10). `ecc-gen` defines correctness, so we use the minimal code. (Superseded an earlier `ceil(log2 bits)+2` framing that wasted a bit at 9/10/257.) | **RESOLVED** |
| **D-3** | Bit-exact vs functional-equivalence correctness? | Byte-exact for the generator's determinism gate; **L3 formal equivalence** for model scoring. | DEFAULTED |
| **D-4** | Do ECC bits live inside the memory macro? | **Yes** (`storage_model: ecc_bits_inside_macro`) — design assumption. | DEFAULTED |
| **D-5** | Does `executable=yes` emit a **C reference model**? | Yes — a self-contained C SECDED codec (`flows/refmodel.py`), a candidate second oracle for C-vs-RTL co-sim (≤ 64-bit codeword for now). | DEFAULTED |

## Candidate legality rules

- **R4** `not (ecc_bypass and bw_wait)` — HYPOTHESIS, `enabled: false`. Should the wrapper accept both?
- **R5** `diagnostic implies not ecc_bypass` — HYPOTHESIS, `enabled: false`. Does syndrome reporting mean anything with the datapath bypassed?

Enable (and add a cardinality test) only once the wrapper semantics are finalised.

## Data quirks (deployment grid)

- `words` grid includes **79** (not a power of two) — kept as-is; `addr_width` handles it.
- `bits` grid includes **257** — kept as-is; minimal `check_bits(257) = 10`.

## Resolved by the reframing (kept for provenance)

The following were about matching an external legacy tool, publication sign-off, or a
partner-hosted deployment. With `ecc-gen` as the reference and the whole repo releasable, they
no longer apply:

- **External-API / sign-off questions** (can any external API see restricted RTL; publish
  without sign-off): **RESOLVED (reframed)** — there is no restricted RTL; the repo is
  releasable; agentic tooling operates on the repo itself.
- **Frontier-closed-model baseline** ("on a public twin only"): **RESOLVED (reframed)** — any
  baseline runs against `ecc-gen` directly; there is no separate public twin.
- **EDA-tool availability / licensed vs open**: open tools (verilator / iverilog / Yosys) are
  the benchmark toolchain; a commercial flow would be a drop-in for licensed PPA (L4).
- **Deployment / SSO / concurrency / reachability**: product-engineering questions for
  whoever later hosts the Workbench; the UI ships a laptop profile that needs no server.
