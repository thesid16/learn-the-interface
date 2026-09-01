"""Config-aware BPE (B2), trained on the corpus. Runs on aicoe.

A Whitespace-pretokenised BPE over the NL specs + serialized configs — far fewer tokens per
design than char-level, which cuts both loss and generation energy. Special ids [PAD]/[BOS]/
[EOS]/[SEP]/[UNK] are inserted programmatically (not via text) so slot boundaries are exact,
and it exposes the digit-token set the grammar decoder constrains int slots to.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from tokenizers import Tokenizer, models, pre_tokenizers, trainers

SPECIALS = ["[PAD]", "[BOS]", "[EOS]", "[SEP]", "[UNK]"]


def train_bpe(texts: Iterable[str], vocab_size: int = 1500) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=SPECIALS, min_frequency=1
    )
    tok.train_from_iterator(texts, trainer)
    return tok


class Vocab:
    """Encoding helpers around a trained BPE, with the special ids and digit-token set."""

    def __init__(self, tok: Tokenizer) -> None:
        self.tok = tok
        self.pad = tok.token_to_id("[PAD]")
        self.bos = tok.token_to_id("[BOS]")
        self.eos = tok.token_to_id("[EOS]")
        self.sep = tok.token_to_id("[SEP]")
        self.size = tok.get_vocab_size()
        self.digit_ids = [
            i for i in range(self.size)
            if (t := tok.id_to_token(i)) is not None and t.isdigit()
        ]

    def enc(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def src_ids(self, nl: str) -> list[int]:
        return [self.bos, *self.enc(nl), self.eos]

    def tgt_ids(self, values: Sequence[str]) -> list[int]:
        out = [self.bos]
        for i, v in enumerate(values):
            out.extend(self.enc(v))
            out.append(self.eos if i == len(values) - 1 else self.sep)
        return out

    def value_ids(self, value: str) -> list[int]:
        return self.enc(value)

    def token_text(self, ids: Sequence[int]) -> str:
        """Concatenate raw token strings (bypasses decode() spacing) — for int slots."""
        return "".join(self.tok.id_to_token(i) or "" for i in ids)
