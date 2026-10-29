PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: setup lint test backfill coverage export clean

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

lint:
	$(BIN)/ruff check src tests

test:
	$(BIN)/pytest

backfill:
	$(BIN)/quant-desk backfill --years 3

coverage:
	$(BIN)/quant-desk coverage

export:
	$(BIN)/quant-desk export

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache src/*.egg-info
