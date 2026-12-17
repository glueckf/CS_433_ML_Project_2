.PHONY: help setup data lint format test check check-data hash-data clean \
	reproduce reproduce-all check-neural-net

PY ?= python3.13
VENV := .venv
BIN := $(VENV)/bin
REPO := glueckf/CS_433_ML_Project_2
DATA_RELEASE := data-v1
# Every script runs as a module from the repo root, without opening windows.
RUN := MPLBACKEND=Agg $(BIN)/python -m scripts.

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup:  ## Create .venv, install all dependencies, install git hooks
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements-dev.txt
	$(BIN)/pip install -e . --no-deps
	@# A zip of the repository has no .git folder, so there is nothing to hook into.
	@if [ -e .git ]; then $(BIN)/pre-commit install; \
	else echo "No .git folder, so no git hooks. The code runs fine without them."; fi
	@echo "Done. Activate with: source $(VENV)/bin/activate"

data:  ## Download the dataset from the GitHub release into data/ and verify it
	@command -v gh >/dev/null || { echo "Needs the GitHub CLI: brew install gh && gh auth login"; exit 1; }
	gh release download $(DATA_RELEASE) --repo $(REPO) --dir data --clobber
	$(MAKE) check-data

lint:  ## Check formatting and lint rules (read-only, same as CI)
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:  ## Auto-fix lint issues and reformat
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

test:  ## Run the test suite
	$(BIN)/pytest

check: lint test  ## Everything CI runs. Run this before opening a pull request.

# The fast core: the frozen final strategy, the test submission, the
# baselines, the data and baseline figures, and the group check.
reproduce: check-data  ## Final strategy, test submission and baselines (about 2 min)
	$(RUN)freeze_final_strategy
	$(RUN)make_submission
	$(RUN)make_data_figures
	$(RUN)run_baselines
	$(RUN)run_baselines --cost total_cost
	$(RUN)make_frontier_figure
	$(RUN)run_group_check

# Everything else, in an order that respects what reads what: the cautious
# version and the best-option figures read method A's and C's tables.
reproduce-all: reproduce  ## Also methods A to D and every study (about 1 hour, see README)
	$(RUN)run_method_a
	$(RUN)run_method_b
	$(RUN)run_method_c
	$(RUN)run_method_d
	$(RUN)make_best_option_figures
	$(RUN)run_no_market
	$(RUN)run_per_llm
	$(RUN)run_method_a_cautious
	$(RUN)run_learning_curve
	$(RUN)run_six_actions

# Kept out of reproduce-all because it alone takes about 2 hours.
check-neural-net: check-data  ## The neural net size and seed check (about 2 hours)
	$(RUN)check_neural_net

check-data:  ## Verify the dataset matches the committed manifest
	cd data && shasum -a 256 -c MANIFEST.sha256

hash-data:  ## Regenerate data/MANIFEST.sha256 (repo owner only, with a new data release)
	cd data && shasum -a 256 $$(ls | grep -v MANIFEST.sha256) > MANIFEST.sha256

clean:  ## Remove caches
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
