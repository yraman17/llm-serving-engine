PY ?= .venv/bin/python

.PHONY: install test test-fast lint format generate serve bench-m2 charts-m2 bench-m3 charts-m3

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

serve:              ## start the OpenAI-compatible server on :8000
	$(PY) -m server --config configs/default.yaml

bench-m2:           ## milestone 2 baseline: sequential engine, Azure conversation trace
	$(PY) -m benchmarks.sweep --experiment m2_baseline --batching sequential \
		--source trace:azure-conv --arrival trace --rates 0.15 0.3 0.45 0.6 -n 100
	$(PY) -m benchmarks.sweep --experiment m2_baseline --batching sequential \
		--source trace:azure-conv --arrival burst --rates 0 -n 100
	$(PY) -m benchmarks.sweep --experiment m2_baseline --batching sequential \
		--source trace:azure-conv --arrival gamma --cv 4 --rates 0.3 -n 100

charts-m2:
	$(PY) -m benchmarks.plot load-sweep --experiment m2_baseline --source trace:azure-conv \
		--arrival trace --out results/charts/m2_load_sweep.png

bench-m3:           ## milestone 3: static batching (batch-size sweep, then load sweep at B=8)
	for b in 1 2 4 8 16 32; do \
		$(PY) -m benchmarks.sweep --experiment m3_static --batching static --max-batch-size $$b \
			--label static-b$$b --source trace:azure-conv --arrival burst --rates 0 -n 100 || exit 1; \
	done
	$(PY) -m benchmarks.sweep --experiment m3_static --batching static --max-batch-size 8 \
		--source trace:azure-conv --arrival trace --rates 0.15 0.3 0.45 0.6 0.9 1.2 -n 100
	$(PY) -m benchmarks.sweep --experiment m3_static --batching static --max-batch-size 8 \
		--source trace:azure-conv --arrival gamma --cv 4 --rates 0.3 -n 100

charts-m3:
	$(PY) -m benchmarks.plot load-sweep --experiment m2_baseline m3_static \
		--labels sequential static --source trace:azure-conv --arrival trace \
		--out results/charts/m3_load_sweep.png
	$(PY) -m benchmarks.plot batch-size --experiment m3_static --out results/charts/m3_batch_size.png
