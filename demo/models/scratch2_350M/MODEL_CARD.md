# scratch2_350M

A **from-scratch** sequence-to-sequence model that reads a natural-language memory
spec and emits the eight-field ECC configuration; a deterministic generator
(`ecc-gen`) then expands that config into verified SECDED RTL. This is the
"learn the interface, not the implementation" model, trained from random init on
templated (spec, config) pairs — **no pre-trained weights**.

## Architecture
- Type: seq2seq encoder-decoder transformer (from-scratch, random init)
- Parameters: **354.35M** (354,351,104)
- d_model 1024 · heads 16 · encoder layers 12 · decoder layers 12
- max sequence length 96
- Precision on disk: float16 (upcast to float32 for CPU inference)

## Tokenizer
- config-aware BPE (Whitespace pre-tokenizer), vocab 1500
- vocab size **1500**; special ids PAD/BOS/EOS/SEP = 0/1/2/3
- The int slots (data width, depth) are decoded over the digit-token subset only.

## Decoding
- grammar-constrained slot decoding: the 8 config slots are filled left-to-right under per-field
  constraints (int / enum / bool), so **every decode is a structurally-valid config**.
  Correctness then rests only on whether the two integers were copied right.

## Training
- 6000 steps · train set 20000 · batch 64 · 4 NL paraphrases/config
- device cuda · wall-clock 1966.7s
- width-disjoint splits (frozen `splits.lock`); test widths never seen in training.

## Measured accuracy (config-exact / encoder-match / legal)
| split | config-exact | encoder-match | legal |
|---|--:|--:|--:|
| val | 0.992 | 1.000 | 1.000 |
| test_id | 0.850 | 0.992 | 0.992 |
| test_ood_width | 0.758 | 0.758 | 1.000 |

- `val`, `test_id` are in-distribution deployment widths; `test_ood_width` is
  held-out widths (the honest generalization number).

## Query it
```
python -m demo.query --model scratch2_350M --spec "Generate a 32-bit single-port memory with SECDED ECC, 128 words deep."
```
or open the demo UI (`make demo`) and pick this model.
