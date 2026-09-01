# ECC Memory-Wrapper Generator — Behavioural Spec

**Status:** reference spec · **Provenance:** written from first principles +
`configs/param_space.yaml`. Releasable. Sections marked **TODO** describe deferred wrapper
features whose semantics are not yet finalised.

This document specifies *what* the generator produces. `ecc-gen` is the reference
implementation of this spec, and the spec is the contract an LLM (or an independent
reimplementation) targets. There is no external tool being matched — `ecc-gen` defines
correctness.

---

## 1. Parameter space

A design is eight fields:

| Field | Type | Product grid (deployment grid → `test_id`) | Train range (what the generator accepts) |
|---|---|---|---|
| `words` | int | 79, 128, 256, 1024, 2048, 4096, 8192 | [16, 65536] |
| `bits` | int (data width, pre-ECC) | 8, 9, 10, 32, 64, 128, 257, 512 | [8, 1024] |
| `mem_type` | enum | SP, DP, DPREG | — |
| `debug` | bool | — | — |
| `diagnostic` | bool | — | — |
| `architecture` | enum | basic, bw_wait | — |
| `ecc_bypass` | bool | — | — |
| `executable` | bool | — | — |

The **product grid** (7 × 8 × 3 × 2⁵ = 5,376 unconstrained; 3,584 legal) is the held-out
test set and is never trained on. The **train range** is far larger and arbitrary-valued:
the generator accepts any integer width/depth in range, which makes the oracle a free,
effectively-infinite, perfectly-labelled data source.

Pending: is `words=79` real (not 80)? is `bits=257` real (not 256)? — see OPEN_QUESTIONS.

## 2. Legality rules

Legality lives entirely in `configs/param_space.yaml` (`rules:`) and is evaluated by a
small AST-whitelisted DSL (`ecc_gen.spec.expr`); it is never reimplemented in Python or
TypeScript. Active rules:

- **R1** `bits >= 8` — CONFIRMED.
- **R2** `bw_wait implies mem_type == SP` — a **design choice**. SECDED byte writes are
  read-modify-write; a single-port memory cannot read+write in one cycle, so it needs a
  wait state — hence `bw_wait ⇒ SP`. Valid counts: SP-only → **3,584**; ¬SP → 4,480.
- **R3** `mem_type in {SP, DP, DPREG}` — CONFIRMED.
- R4, R5 — candidate rules, `enabled: false` (see OPEN_QUESTIONS).

A config is **legal** iff it is within domain and violates no enabled rule. Violations are
surfaced by id (`R2`) so the UI can name the rule, not just say "invalid".

## 3. Derived quantities

- `check_bits` = **minimal SECDED**: the smallest `r` with `2^(r-1) ≥ bits + r` (the minimal
  Hsiao `r`). No over-provisioning — e.g. `bits ∈ {9, 10, 257}` give 5, 5, 10. `ecc-gen` is
  the reference, so there is no external formula to match; minimal Hsiao defines correctness.
  (An earlier framing replicated `ceil(log2(bits)) + 2`, which wasted one bit at 9/10/257.)
- `stored_width = bits + check_bits`.
- `addr_width = ceil(log2(words))`.

## 4. ECC scheme — SECDED (single-error-correct, double-error-detect)

### 4.1 Code

A systematic `(n, k)` code with `k = bits` data bits, `r = check_bits` check bits, and
`n = k + r`. Default construction: **Hsiao** (odd-weight-column). The construction is a
pluggable knob (`ecc_gen.codes.build_hmatrix`, `construction=`) so an alternative
construction can be swapped in without touching the codec.

The parity-check matrix **H** is `r × n`; column `p` is the set of check bits that codeword
position `p` participates in. Invariants (Hsiao):

1. Every column is **nonzero** (else that bit's error is invisible).
2. Every column is **distinct** (else two errors share a syndrome — aliasing).
3. Every column has **odd Hamming weight**.

Systematic layout: positions `[0, k)` are data; positions `[k, n)` are check bits, whose
columns are the `r` unit vectors (weight 1, odd). Data columns are the odd-weight vectors of
weight ≥ 3, taken weight-ascending then lexicographic — a deterministic, canonical order.
Capacity: `r` check bits host up to `2^(r-1) − r` data bits; minimal `check_bits` is exactly
the smallest `r` that satisfies this for the given width.

### 4.2 Encode / decode semantics

- **Encode(data):** check bit `i` = XOR of the data bits whose column has row `i` set.
  Codeword = data in the low `k` bits, check in the next `r`.
- **Syndrome(word):** `s_i` = parity of the word bits whose column has row `i` set.
  `s = 0` ⇔ the word is a valid codeword.
- **Decode(word):**
  - `s = 0` → **no error**.
  - `s` odd-weight → **single error** at the position whose column equals `s`; correct it.
    (Odd `s` that matches no column ⇒ ≥3 errors; refuse to miscorrect, report detected.)
  - `s` nonzero even-weight → **double error detected**, uncorrectable.

**Why it is SECDED.** Single-error syndromes are exactly the (odd-weight) columns; a
double-error syndrome is the XOR of two odd-weight columns, hence **even** and (columns
distinct) **nonzero**. Odd vs even parity makes the two sets disjoint, so a double error can
never be silently miscorrected as a single error. Proven structurally and asserted by
property tests over every width 8…1024 (exhaustive 1-bit correction, 2-bit detection, no
zero/duplicate columns).

## 5. Config identity

Canonical form = the eight fields, key-sorted, serialised as compact JSON under a scheme
tag; `config_sha` = SHA-256 of that. Same config → same digest, always (byte-reproducible);
insertion order is irrelevant. `config_sha` keys the reference snapshot and, later, `splits.lock`
— so the canonicalisation is versioned (`CANON_SCHEME`) and changing it is a deliberate act
that invalidates every hash (a pinned-digest test guards against doing it by accident).

## 6. Emitted artifacts — TODO

The full wrapper option matrix — what each option *does* at the RTL level (ports, cycles,
assertions, FSMs) — is being finalised as `ecc-gen`'s wrapper emitter matures. Skeleton:

- `encoder<n>.v`, `decoder<n>.v` — combinational SECDED, depend on `bits` **alone** (~8
  unique files across the product grid — the leakage trap; see docs/leakage_report.md).
- `wrapper.v` — memory-macro instantiation, port logic, and the option matrix. All the
  combinatorial variety lives here.
- `tb.sv` — self-checking testbench (fault-injection sweep).
- `synth/*.tcl`, `atpg/*.sh`, `lib/*.ptbl` — flow artifacts (P1.6).

Per-option behaviour to document from the RTL (each is a TODO until confirmed):

| Option | Question to answer from the RTL |
|---|---|
| `debug` | Extra ports? scan/observability? |
| `diagnostic` | Syndrome / error-counter reporting — what registers, what interface? |
| `bw_wait` | Byte-write read-modify-write FSM; wait-state timing; why SP-only (R2). |
| `ecc_bypass` | Datapath mux that skips encode/decode — timing and interaction with `bw_wait`/`diagnostic` (R4/R5). |
| `executable` | Does it emit a **C reference model**? If so → a free second oracle. |

Every claim in §6 is currently unverified and must not be treated as ground truth until the
read-through lands.
