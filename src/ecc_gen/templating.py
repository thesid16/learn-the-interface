"""The single Jinja2 environment for all emitted artifacts (RTL and flows).

Artifacts are emitted **only** through templates (CONVENTIONS.md invariant 6) and must be
byte-reproducible (invariant 2): no dates, hostnames, or unordered iteration ever reach a
template. Template names are unique across the loader's directories.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

_ROOT = Path(__file__).parent
TEMPLATE_DIRS = (_ROOT / "rtl" / "templates", _ROOT / "flows" / "templates")


@lru_cache(maxsize=1)
def env() -> Environment:
    return Environment(
        loader=FileSystemLoader([str(d) for d in TEMPLATE_DIRS]),
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        undefined=StrictUndefined,
        autoescape=False,
    )
