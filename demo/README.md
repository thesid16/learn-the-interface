# ECC Generator — live demo

A demo you can run on a laptop that shows the paper's thesis end-to-end:

> **A natural-language memory spec → a tiny from-scratch model's 8-field config →
> the deterministic `ecc-gen` expands it → the oracle proves the RTL correct.**

The star is that the model doing the "AI" part is **~10M parameters and runs on this
laptop's CPU in tens of milliseconds** — it only has to emit the *interface* (the
config); the verified generator writes the *implementation*. The big models
(Qwen 32B / MoE / 1.5B) live on the aicoe GPU box and can be queried on demand.

## Run it
```
make demo          # -> http://127.0.0.1:8000   (opens your browser)
```
or directly: `.venv/bin/python -m demo.server`.

Type a spec (or click an example), pick a model, hit **Generate & Verify**. You'll
see the model's config, the RTL `ecc-gen` produced, and the oracle's verdict
(L1 elaborate + L2 exhaustive single-bit fault injection). Nothing unverified is shown.

## Query from the command line
```
python -m demo.query --list
python -m demo.query --model scratch2_10M --spec "32-bit single-port SECDED, 128 words deep"
python -m demo.query --model scratch2_10M --spec "..." --show-rtl
python -m demo.query --model scratch2_10M --spec "..." --no-grammar   # ablation
```

## The models folder — inspect the weights yourself
Each imported from-scratch model is a self-contained artifact under `demo/models/`:
```
demo/models/scratch2_10M/
  weights.pt        the trained weights (fp16 state_dict; ~20 MB) — fetch separately, see below
  tokenizer.json    the tokenising method — the config-aware BPE, vocab + merges
  model_meta.json   architecture, training config, and measured accuracy (machine-readable)
  MODEL_CARD.md     the same, human-readable
```
`scratch2_10M / 50M / 125M / 350M` is the scaling sweep. They were trained from
random initialisation on a GPU (`ecc_train.scratch2.export`) on templated
(spec, config) pairs over **width-disjoint** splits, then imported here — they run
on CPU, no GPU or network needed.

**Weights aren't committed directly** (19 MB–679 MB is awkward for git); they're
attached to this repo's [Releases](../../releases) page instead. Fetch them once with:
```bash
bash demo/models/download_weights.sh
```

## The big models (aicoe, on demand)
The Qwen 32B / MoE / 1.5B models are too large for a laptop, so the UI queries them
**live on the aicoe GPU box over SSH** (`demo/aicoe_infer.py` runs there; the Mac
proxies via `demo/infer_remote.py`). This needs the shared SSH connection up — run
**`bash demo/connect_aicoe.sh up`** once and leave it (that's the "connect once, don't
burst" safeguard: every query multiplexes over the one socket, so aicoe's fail2ban is
never triggered). The 1.5B answers in ~6 s; the 32B loads 4-bit (~30 s the first time)
then answers and is the most accurate big model.

If aicoe is unreachable or busy, the UI **falls back to the model's measured card**
(accuracy + energy from the study) — the demo never hard-fails on the network. The
"aicoe GPU" dot in the header shows whether the box is currently reachable.

> **Status: working.** Both big models query live once the connection is up. The
> earlier "tokenizer" error was a wrong-path bug (the ModelScope cache stores files under
> `snapshots/<rev>/`, not the top dir) — fixed by the resolver in `aicoe_infer.py`. Note
> the base few-shot models are ~0.60 (1.5B) / 0.83 (32B) accurate — they sometimes add an
> option you didn't ask for; that's the paper's point, and the oracle refuses anything
> illegal. The **local from-scratch models are still the star** and need nothing but this laptop.

## The comparison plot
The bottom chart is the paper's Pareto: config-exact accuracy vs. **joules per correct
design** (log-x), every model from `RESULTS.lock`. The from-scratch models sit in the
low-energy corner; the 32B fine-tunes buy the last accuracy points at 100–3000× the
energy per correct design. The model you just queried is ringed.

## Code layout (for review)
```
demo/
  server.py        FastAPI: /api/models, /api/infer, /api/examples, /api/health, and the UI
  infer_local.py   load an artifact, run grammar-constrained decoding on CPU
  infer_remote.py  best-effort SSH proxy to aicoe (with measured fallback)
  aicoe_infer.py   runs ON aicoe: few-shot base-model inference -> config JSON
  pipeline.py      config -> RTL (ecc-gen) -> verify (ecc-bench). Illegal is refused, not repaired.
  registry.py      what's queryable + each model's measured stats
  query.py         the CLI
  static/index.html  the single-page UI (no build step; inline CSS/JS)
  models/          the imported from-scratch artifacts
```

## Notes
- **Verification on a laptop** is L1 (elaborate, iverilog) + L2 (fault-injection sim).
  L0 lint (verilator) and L3 formal equivalence (yosys) aren't installed on the Mac; the
  full L0–L3 runs on aicoe. L2's exhaustive single-bit fault injection is what proves the
  SECDED datapath actually corrects.
- **Every number is honest.** The Pareto uses the study's `RESULTS.lock`; the live query
  shows the model's actual output and measured latency; the model cards show each
  artifact's own training-eval accuracy. These are three different measurements, each labelled.
- Fetch the pre-trained weights with `bash demo/models/download_weights.sh`, or
  regenerate any of them from scratch with
  `python -m ecc_train.scratch2.export --size 10M --steps 6000 --out demo/models/scratch2_10M`
  (needs a GPU for the big sizes; the 10M trains fine on CPU too).
