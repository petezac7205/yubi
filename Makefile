IMAGE_NAME := yubi-bondpricer
PYTHON := python
OUT_DIR := $(CURDIR)/out

.PHONY: build run test bench run-local test-local bench-local

build:
	docker build -t $(IMAGE_NAME) .

run: build
	mkdir -p $(OUT_DIR)
	docker run --rm -v "$(OUT_DIR):/app/out" $(IMAGE_NAME) \
		python -m bondpricer price --out /app/out
	docker run --rm -v "$(OUT_DIR):/app/out" $(IMAGE_NAME) \
		python -m bondpricer demand --out /app/out

test: build
	docker run --rm $(IMAGE_NAME) pytest -q

bench: build
	mkdir -p $(OUT_DIR)
	docker run --rm -v "$(OUT_DIR):/app/out" $(IMAGE_NAME) \
		python -m bondpricer bench --out /app/out

run-local:
	mkdir -p out
	PYTHONPATH=src $(PYTHON) -m bondpricer price --out out
	PYTHONPATH=src $(PYTHON) -m bondpricer demand --out out

test-local:
	PYTHONPATH=src $(PYTHON) -m pytest -q

bench-local:
	mkdir -p out
	PYTHONPATH=src $(PYTHON) -m bondpricer bench --out out
