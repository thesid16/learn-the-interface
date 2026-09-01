"""Mutation engine for the repair task (P2.6).

Inject a realistic bug into correct RTL; the golden gives the fix for free, so every
mutation yields a (broken, fixed) training pair. Mutations are deterministic text edits on
the emitted flat RTL. Each returns the broken text + a label, or None if not applicable.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable

# A mutation: (file-name predicate, edit fn). The edit returns (broken_text, label) or None.
Edit = Callable[[str, random.Random], "tuple[str, str] | None"]


def _flip_parity_term(text: str, rng: random.Random) -> tuple[str, str] | None:
    lines = text.splitlines(keepends=True)
    cand = [i for i, ln in enumerate(lines) if "assign check_out[" in ln and " ^ " in ln]
    if not cand:
        return None
    i = rng.choice(cand)
    terms = re.findall(r"data_in\[\d+\]", lines[i])
    if len(terms) < 2:
        return None
    drop = rng.choice(terms)
    broken = lines[i].replace(f" ^ {drop}", "", 1)
    if broken == lines[i]:
        broken = lines[i].replace(f"{drop} ^ ", "", 1)
    if broken == lines[i]:
        return None
    lines[i] = broken
    return "".join(lines), f"dropped parity term {drop}"


def _corrupt_syndrome_const(text: str, rng: random.Random) -> tuple[str, str] | None:
    matches = list(re.finditer(r"(syndrome == \d+'b)([01]+)", text))
    if not matches:
        return None
    m = rng.choice(matches)
    bits = list(m.group(2))
    pos = rng.randrange(len(bits))
    bits[pos] = "1" if bits[pos] == "0" else "0"
    broken = text[: m.start(2)] + "".join(bits) + text[m.end(2) :]
    return broken, "flipped a bit in a decoder syndrome constant"


def _off_by_one_index(text: str, rng: random.Random) -> tuple[str, str] | None:
    matches = list(re.finditer(r"data_in\[(\d+)\]", text))
    if not matches:
        return None
    m = rng.choice(matches)
    broken = text[: m.start()] + f"data_in[{int(m.group(1)) + 1}]" + text[m.end() :]
    return broken, f"off-by-one on data_in[{m.group(1)}]"


def _break_store_condition(text: str, rng: random.Random) -> tuple[str, str] | None:
    if "if (en & we)" not in text:
        return None
    return text.replace("if (en & we)", "if (en | we)", 1), "corrupted memory write enable (& -> |)"


_MUTATIONS: dict[str, Edit] = {
    "flip_parity_term": _flip_parity_term,
    "corrupt_syndrome_const": _corrupt_syndrome_const,
    "off_by_one_index": _off_by_one_index,
    "break_store_condition": _break_store_condition,
}


def mutate_design(files: dict[str, str], seed: int) -> dict[str, str] | None:
    """Pick an applicable mutation deterministically and return a repair pair.

    ``files`` is the flat RTL fileset. Returns {file, mutation, broken, fixed} or None.
    """
    rng = random.Random(seed)
    order = sorted(files)
    for name in rng.sample(order, len(order)):
        text = files[name]
        for mut_name in rng.sample(sorted(_MUTATIONS), len(_MUTATIONS)):
            result = _MUTATIONS[mut_name](text, rng)
            if result is not None:
                broken, label = result
                return {
                    "file": name, "mutation": mut_name, "detail": label,
                    "broken": broken, "fixed": text,
                }
    return None
