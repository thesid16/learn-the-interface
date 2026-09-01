.DEFAULT_GOAL := help
UV ?= uv

.PHONY: help setup test lint fmt typecheck golden-diff determinism splits data \
        leakage-report tokens bench demo

help:
	@echo "ecc-ai — make targets"
	@echo "  setup       uv sync (create .venv, install deps + project editable)"
	@echo "  test        uv run pytest (+ hypothesis)"
	@echo "  lint        ruff check + mypy --strict"
	@echo "  fmt         ruff format + ruff check --fix"
	@echo "  typecheck   mypy --strict"
	@echo "  demo        live demo UI: from-scratch models on CPU -> http://localhost:8000"
	@echo "  bench       run the ecc-bench verification harness (self-test at 64 bits)"
	@echo "  --- need a generated corpus (aicoe) ---"
	@echo "  golden-diff determinism data leakage-report"

setup:
	$(UV) sync

test:
	$(UV) run pytest

lint:
	$(UV) run ruff check .
	$(UV) run mypy

fmt:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

typecheck:
	$(UV) run mypy

golden-diff:
	$(UV) run ecc-gen golden-diff --golden golden/

determinism:
	$(UV) run ecc-gen determinism

splits:
	$(UV) run ecc-data splits --lock configs/splits.lock

data:
	$(UV) run ecc-data build --out data/corpus --train 2000 --cap 500 --repair 50 --underspec 50

leakage-report:
	$(UV) run ecc-data leakage

tokens:
	$(UV) run ecc-data tokens

bench:
	cd bench && $(UV) run python run_bench.py --bits 64

demo:
	@echo "ECC live demo -> http://127.0.0.1:8000   (Ctrl-C to stop)"
	@( sleep 1 && (open http://127.0.0.1:8000 2>/dev/null || true) ) &
	@.venv/bin/python -m demo.server
