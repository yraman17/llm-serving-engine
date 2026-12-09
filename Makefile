PY ?= .venv/bin/python

.PHONY: install test test-fast lint format generate

install:            ## create the venv and install the package with dev extras
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev]"

test:               ## full suite, including model-parity tests (downloads weights)
	$(PY) -m pytest -q

test-fast:          ## skip anything that loads the real model
	$(PY) -m pytest -q -m "not slow"

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

generate:           ## make generate PROMPT="Explain paged attention."
	$(PY) scripts/generate.py "$(PROMPT)"
