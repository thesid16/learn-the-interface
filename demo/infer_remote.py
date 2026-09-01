"""Best-effort live query of the big models on the aicoe GPU box, over SSH.

The local server shells to aicoe through the shared ControlMaster socket and runs
`demo.aicoe_infer` there. If aicoe is unreachable, slow, or the GPU is busy, the
caller catches RemoteUnavailableError and falls back to the model's measured card --- the
demo never hard-fails on the network.
"""

from __future__ import annotations

import json
import subprocess
import time
from typing import Any

CONTROL_PATH = "/tmp/aicoe-cm"
AICOE_REPO = "~/ecc-ai"


class RemoteUnavailableError(Exception):
    """aicoe could not answer (down, slow, GPU busy, model not cached)."""


def aicoe_reachable() -> bool:
    """True if the shared ControlMaster socket has a live connection."""
    try:
        p = subprocess.run(
            ["ssh", "-o", f"ControlPath={CONTROL_PATH}", "-O", "check", "aicoe"],
            capture_output=True, text=True, timeout=8,
        )
        return p.returncode == 0
    except Exception:
        return False


def remote_infer(
    model_entry: dict[str, Any], spec: str, *, timeout: float = 240.0,
) -> dict[str, Any]:
    """Run one query on aicoe. Returns {values, config, gen_ms, ...}; raises on failure."""
    ms = model_entry.get("modelscope")
    style = model_entry.get("style", "fewshot")
    if not ms:
        raise RemoteUnavailableError("no aicoe model configured for this entry")
    cmd = [
        "ssh", "-o", f"ControlPath={CONTROL_PATH}", "-o", "ConnectTimeout=15", "aicoe",
        f"cd {AICOE_REPO} && .venv/bin/python -m demo.aicoe_infer "
        f"--model '{ms}' --style {style} --stdin",
    ]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, input=spec, capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
        raise RemoteUnavailableError(f"ssh: {e}") from e
    if p.returncode != 0:
        raise RemoteUnavailableError((p.stderr or "aicoe inference failed").strip()[-300:])
    try:
        data = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:
        raise RemoteUnavailableError(f"unparseable aicoe output: {p.stdout[-200:]!r}") from e
    data["round_trip_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return data
