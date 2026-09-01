"""Schema-aware serialization for the DSL seq2seq (torch-free, so it's Mac-testable).

A config becomes 8 value tokens in canonical field order, joined by a [SEP] marker:
    ``79 [SEP] 8 [SEP] SP [SEP] 0 [SEP] 0 [SEP] basic [SEP] 0 [SEP] 0``
The grammar decoder fills these slots under per-field constraints (int / enum / bool), so
every decode is a structurally-valid config; correctness then rests only on the int values.
"""

from __future__ import annotations

from ecc_gen.spec import EccConfig, ParamSpace

SEP = "[SEP]"


def field_order(space: ParamSpace) -> tuple[str, ...]:
    return space.field_order


def value_token(cfg: EccConfig, field: str) -> str:
    v = getattr(cfg, field)
    if isinstance(v, bool):
        return "1" if v else "0"
    return str(v)


def serialize(cfg: EccConfig, space: ParamSpace) -> list[str]:
    return [value_token(cfg, f) for f in field_order(space)]


def serialize_text(cfg: EccConfig, space: ParamSpace) -> str:
    return f" {SEP} ".join(serialize(cfg, space))


def deserialize(values: list[str], space: ParamSpace) -> EccConfig | None:
    order = field_order(space)
    if len(values) != len(order):
        return None
    data: dict[str, object] = {}
    for field, raw in zip(order, values, strict=True):
        kind = space.param_type(field)
        if kind == "int":
            if not raw.isdigit():
                return None
            data[field] = int(raw)
        elif kind == "enum":
            if raw not in space.enum_values(field):
                return None
            data[field] = raw
        else:  # bool
            if raw not in ("0", "1"):
                return None
            data[field] = raw == "1"
    try:
        return EccConfig(**data)
    except Exception:
        return None
