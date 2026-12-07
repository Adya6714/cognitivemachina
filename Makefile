UV ?= uv

.PHONY: sync test test-heavy test-gpu lint

sync:
	$(UV) sync --frozen --group dev

test:
	$(UV) run pytest -m "not heavy and not gpu"

test-heavy:
	$(UV) run pytest -m "heavy and not gpu"

test-gpu:
	$(UV) run pytest -m "gpu"

lint:
	$(UV) run ruff check xscale $(wildcard tests scripts)
