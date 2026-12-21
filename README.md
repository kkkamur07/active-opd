# What Makes Training Data Useful for On-Policy Distillation?

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

Code, Hydra configurations, and logged metrics for *What Makes Training Data Useful for On-Policy Distillation?*.

## What this project is about

On-policy distillation (OPD) trains a smaller student model on its own rollouts using per-token reverse-KL supervision from a larger frozen teacher. Most recent OPD work studies which tokens to supervise inside rollouts that have already been generated. This codebase tests which questions and which rollouts are worth training on under a fixed training budget.

All experiments train a Qwen3.5-2B student from a frozen Qwen3.5-9B teacher on competition math problems from an OpenThoughts dataset. Every selection rule runs for 60 optimizer steps across 4 refreshes of 15 steps, training on 480 rollouts per refresh at an 8,192-token cap. The codebase implements three selection criteria at the question level and at the rollout level:

- Answer correctness partitions questions into four groups based on whether the teacher and base student solve them (Teacher only, Both solve, Mixed, Neither solves).
- Teacher-student disagreement ranks candidate questions or rollouts by mean token-level reverse KL and trains on the top, middle, or bottom third.
- Student uncertainty ranks candidate questions (from a single rollout, with no teacher scoring) or rollouts by mean next-token entropy and keeps the top third.

## Why this matters and who should care

Scoring and distilling every candidate rollout is expensive, especially with long reasoning traces. If you train reasoning models with OPD, build distillation data pipelines, or study active data selection for language models, two results from these runs apply directly to your setup:

1. Spend your screening budget on choosing questions rather than filtering rollouts within a question. Across MATH-500, GSM8K, and Minerva Math, question selection gives consistent gains over standard random OPD, while rollout filtering within a fixed question performs no better than random. More than 80% of reverse-KL and entropy variance lies between questions rather than across rollouts of the same question.
2. You do not need teacher inference to pick good questions. Ranking questions by the student's next-token entropy on a single rollout gains +1.08 avg@4 on MATH-500 (+1.98 on GSM8K), matching full four-rollout reverse-KL question selection (+1.09 on MATH-500, +2.23 on GSM8K) without running the teacher during screening.

## Main results

Mean accuracy across steps 15, 30, 45, and 60 over three seeds with disjoint training questions (paired differences vs. standard OPD in percentage points). Full per-seed tables live in `EXPERIMENTS.md`.

| Rule | Level | MATH-500 Δ avg@4 | GSM8K Δ avg@4 | Minerva Δ avg@4 |
|---|---|---:|---:|---:|
| Standard OPD (`random`) | Baseline | 42.58% | 62.99% | 17.12% |
| Teacher only (`t_right_s_wrong`) | Question | +1.22 | +3.01 | +0.60 |
| Rev. KL high (`qkl_high`) | Question | +1.09 | +2.23 | +0.77 |
| Entropy high, 1 rollout (`qent1_high`) | Question | +1.08 | +1.98 | +0.31 |
| Both solve (`both_right`) | Question | +0.91 | +3.09 | +0.31 |
| Neither solves (`both_wrong`) | Question | -1.26 | -3.38 | -1.25 |
| Rollout rules (`kl_*`, `ent_top4`) | Rollout | -0.27 to -0.01 | -0.64 to -0.07 | -0.29 to -0.02 |

## How to run it

```bash
make setup        # Install GPU training env (Linux + CUDA 13: torch, vllm, trl, liger-kernel)
make setup-cpu    # Install CPU/macOS env (tests, results aggregation, dry runs; no vllm)
make test         # Run the full unit & pipeline test suite on CPU
make results      # Recompute MATH-500 summary tables from committed results/runs/
make dry-run      # Fast CPU dry run to inspect the execution plan (override with EXP=...)
make bank         # Build or resume the correctness question bank (2 GPUs; override GPUS=...)
make run          # Run one GPU experiment (e.g. make run EXP=question_entropy ARGS="seed=123")
make reproduce    # Reproduce the question bank + all 12 paper runs + summary tables
make help         # Print all targets and defaults
```

### Setup

Requires Python 3.12. For GPU training and rollout generation (Linux + CUDA 13 wheels: `torch==2.11.0`, `vllm==0.26.0`, `trl==1.10.0`):

```bash
uv sync --extra train
uv pip install pytest
```

For CPU-only / macOS verification (tests, results aggregation, and dry-run plans without `vllm`):

```bash
uv sync --extra test
```

### Reproduce all 12 runs

The reproduction script builds the correctness question bank and runs all four experiments across three seeds (42, 1042, 2042). It requires 2 x 80 GB GPUs and resumes automatically after any interruption:

```bash
bash experiments/run_all.sh
python experiments/aggregate_results.py --runs-dir outputs/runs --full
```

To recompute the MATH-500 summary tables on CPU, use the committed metrics in `results/runs/`:

```bash
python experiments/aggregate_results.py --runs-dir results/runs --out /tmp/summary.json
```

### Run a single experiment

The four experiment configs are `answer_level`, `question_kl`, `question_entropy`, and `correctness`:

```bash
# 1. Build the question bank once (2 GPUs), then run any experiment (resumes automatically)
python -m apod.question_bank --bank-dir outputs/runs/bank-8k --gpus 0,1
python -m apod.pipeline +experiment=question_entropy

# 2. Or run your own custom experiment (custom seed, models, or extra GSM8K/Minerva Math evals)
python -m apod.pipeline +experiment=question_entropy seed=123 \
    driver.monitor_sets='[gsm8k,minervamath]' output_dir=outputs/runs/my-run

# 3. Fast CPU dry run to inspect the execution plan (no GPU or question bank needed)
python -m apod.pipeline +experiment=question_entropy driver.dry_run=true \
    output_dir=/tmp/plan tracking.mode=disabled
```

### Run tests

```bash
CUDA_VISIBLE_DEVICES= python -m pytest -q -p no:anyio tests
```

`tests/test_results.py` checks that `results/summary.json` matches what `experiments/aggregate_results.py` computes from `results/runs/`.

## Repository layout

```text
apod/                     core library
  pipeline.py             training loop: sample, score, select, and train every 15 steps
  selection.py            question-level and rollout-level selection rules
  question_bank.py        correctness labeling (4 student + 4 teacher rollouts per question)
  grading.py              strict \boxed{} answer grading with Math-Verify
  data/                   OpenThoughts and MATH-500 loaders, JSONL I/O
  models/                 vLLM and Hugging Face model wrappers
  stages/                 GPU subprocess stages:
    generate.py           rollout generation and MATH-500 evaluation (vLLM)
    entropy.py            student next-token entropy scoring
    teacher_kl.py         exact per-token reverse KL to the frozen teacher
    train.py              OPD training step (TRL GKD, beta=1, lambda=0)
  dry_run.py              CPU stand-ins for tests and plan checks
conf/                     Hydra configs; conf/experiment/ defines the four experiments
experiments/
  run_all.sh              reproduces the question bank and all 12 runs
  aggregate_results.py    recomputes summary tables from results/runs/
results/
  runs/*/metrics.jsonl    per-run MATH-500 metrics for all 12 runs
  summary.json            aggregated MATH-500 results
tests/                    unit tests, dry-run pipeline tests, and results checks
EXPERIMENTS.md            run configuration record and full MATH-500 results table
```

## License

This project is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
