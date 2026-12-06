IMAGE ?= yubi-illiquid-valuation:1.0.0
PORT  ?= 8000

.PHONY: run build eval test bench lint shell

## One command: build the image, run the headless evaluation, then serve UI + API on :$(PORT)
run: build
	docker run --rm --init -p $(PORT):8000 $(IMAGE) run

build:
	docker build -t $(IMAGE) .

## Headless evaluation only (exit code 1 if any invariant check fails)
eval: build
	docker run --rm --init $(IMAGE) evaluate

## Full test suite (unit, edge-case, property-based, invariants I1-I10, golden regression) inside Docker
test: build
	docker run --rm --init --entrypoint python $(IMAGE) -m pytest tests

## Multi-seed benchmark with bootstrap CIs; writes src/results/bench.json to the host
bench: build
	docker run --rm --init -u $$(id -u) -v $(CURDIR)/src/results:/app/src/results $(IMAGE) bench

lint: build
	docker run --rm --init --entrypoint sh $(IMAGE) -c "ruff check src tests && mypy src/illiquid_pricer"
