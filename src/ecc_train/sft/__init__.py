"""Track-A adaptation of an instruct coder model: A0 zero-shot, A3 LoRA SFT.

Torch/transformers/peft code — runs on the aicoe GPUs, excluded from the Mac gates. The task
is the same NL->config interface as the from-scratch model, so metrics are directly
comparable across RAG / from-scratch / fine-tuned rows.
"""

from __future__ import annotations
