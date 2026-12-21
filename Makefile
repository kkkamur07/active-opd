.PHONY: help setup setup-cpu test results dry-run bank run reproduce

EXP  ?= question_entropy
GPUS ?= 0,1
ARGS ?=

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-12s %s\n", $$1, $$2}'

setup: ## Install GPU training environment (Linux + CUDA 13)
	uv sync --extra train
	uv pip install pytest

setup-cpu: ## Install CPU/macOS environment (tests, aggregation, dry runs)
	uv sync --extra test

test: ## Run the test suite on CPU
	CUDA_VISIBLE_DEVICES= uv run --no-sync python -m pytest -q -p no:anyio tests

results: ## Recompute MATH-500 summary tables from committed results/runs/
	uv run --no-sync python experiments/aggregate_results.py --runs-dir results/runs --out /tmp/summary.json

dry-run: ## Fast CPU dry run (override with EXP=answer_level|question_kl|question_entropy|correctness)
	uv run --no-sync python -m apod.pipeline +experiment=$(EXP) driver.dry_run=true \
		output_dir=/tmp/plan/$(EXP) tracking.mode=disabled $(ARGS)

bank: ## Build or resume the correctness question bank (2 GPUs by default)
	uv run --no-sync python -m apod.question_bank --bank-dir outputs/runs/bank-8k --gpus $(GPUS)

run: ## Run a single GPU experiment (e.g. make run EXP=question_entropy ARGS="seed=123")
	uv run --no-sync python -m apod.pipeline +experiment=$(EXP) $(ARGS)

reproduce: ## Reproduce the question bank and all 12 runs (2 x 80 GB GPUs)
	PY=.venv/bin/python bash experiments/run_all.sh
	uv run --no-sync python experiments/aggregate_results.py --runs-dir outputs/runs --full
