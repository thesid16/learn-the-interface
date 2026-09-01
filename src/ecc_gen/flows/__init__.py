"""Flow artifacts: synthesis scripts and the executable C reference model (P1.6).

ATPG (.sh) and vendor-specific .ptbl/.csh/.libinfo formats are TODO — deferred flow
artifacts, out of scope for the current increment.
"""

from __future__ import annotations

from .refmodel import render_ref_model
from .synth import render_synth

__all__ = ["render_ref_model", "render_synth"]
