PYTHON ?= python3
VENV ?= .venv
ASSET ?= BTC
PAPER_SYMBOL ?= BTCUSD
BIN := $(VENV)/bin

.PHONY: setup lint test backfill derivatives features dataset evaluate diagnostics signals recommend recommend-save analyze analyze-refresh analyze-add paper-list paper-evaluate paper-report paper-take paper-skip brief status nightly scheduler-install scheduler-uninstall fallback coverage quality context context-coverage export clean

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

derivatives:
	$(BIN)/quant-desk derivatives --years 3

features:
	$(BIN)/quant-desk features

dataset:
	$(BIN)/quant-desk dataset

evaluate:
	$(BIN)/quant-desk evaluate --horizon 7

diagnostics:
	$(BIN)/quant-desk diagnostics --horizon 7

signals:
	$(BIN)/quant-desk signals --horizon 7

recommend:
	$(BIN)/quant-desk recommend --horizon 7

recommend-save:
	$(BIN)/quant-desk recommend --horizon 7 --save

analyze:
	$(BIN)/quant-desk analyze $(ASSET)

analyze-refresh:
	$(BIN)/quant-desk analyze $(ASSET) --refresh

analyze-add:
	$(BIN)/quant-desk analyze $(ASSET) --add

paper-list:
	$(BIN)/quant-desk paper list

paper-evaluate:
	$(BIN)/quant-desk paper evaluate

paper-report:
	$(BIN)/quant-desk paper report

paper-take:
	$(BIN)/quant-desk paper take $(PAPER_SYMBOL)

paper-skip:
	$(BIN)/quant-desk paper skip $(PAPER_SYMBOL)

brief:
	$(BIN)/quant-desk brief

status:
	$(BIN)/quant-desk status

nightly:
	./scripts/nightly.sh

scheduler-install:
	./scripts/install_scheduler.sh

scheduler-uninstall:
	./scripts/uninstall_scheduler.sh

fallback:
	$(BIN)/quant-desk fallback --years 2

coverage:
	$(BIN)/quant-desk coverage

quality:
	$(BIN)/quant-desk quality --strict
	$(BIN)/quant-desk quality --dataset derivatives --strict
	$(BIN)/quant-desk quality --dataset features --strict
	$(BIN)/quant-desk quality --venue yahoo

context:
	$(BIN)/quant-desk context all

context-coverage:
	$(BIN)/quant-desk context coverage

export:
	$(BIN)/quant-desk export

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache src/*.egg-info
