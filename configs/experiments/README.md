# Experiment declarations — one YAML per paper row

Each file declares a row of the study: its regime, representation, exact command, splits, metrics,
results location, and status. `make` / CI reads these; results land in `results/<id>/`. Schema:

```yaml
id:              A3            # short experiment id, referenced from docs/*.md and RESULTS.lock
name:            human label
regime:          from-scratch | few-shot | nn-copy | RAG | LoRA-SFT | full-SFT | CPT-SFT | verifier-RL
representation:  L_cfg | L_hmatrix | L_param | L_raw
track:           A | B
command:         the exact reproduction command
splits:          [val, test_id, ...]
metrics:         [config_exact, formal_equiv, j_correct, ...]
results:         results/<dir>/          # or null if not yet run
status:          done | pending | blocked
notes:           one-line finding or blocker
```

`status: pending` rows are the open T2 cells (see `docs/T2_master.md`).
