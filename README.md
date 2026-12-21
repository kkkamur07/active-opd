# What Makes Training Data Useful for On-Policy Distillation?

<<<<<<< HEAD
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

Code, configurations and results for *What Makes a Rollout Worth Correcting? Active On-Policy
Distillation for Mathematical Reasoning*. A Qwen3.5-2B student learns from a frozen Qwen3.5-9B
teacher on its own answers (on-policy distillation, reverse KL); a selection rule decides which
questions and answers receive the teacher's correction.
=======
Code, configurations, and results for *What Makes Training Data Useful for On-Policy Distillation?*.
A Qwen3.5-2B student learns from a frozen Qwen3.5-9B teacher on its own rollouts (on-policy distillation, reverse KL); selection rules choose which questions or rollouts receive teacher supervision under a fixed training budget.
>>>>>>> 5cd19b6 (chore: anonymize, clean stale code, and organize repository)

## Layout

```
apod/                     library
  pipeline.py             training loop: sample -> score -> select -> train, every 15 steps
  selection.py            selection rules (answer level and question level)
  question_bank.py        correctness labels (4 student + 4 teacher answers per question)
  grading.py              answer checking (Math-Verify, boxed answer required)
  data/                   datasets and JSONL I/O
  models/                 vLLM and Hugging Face model loading
  stages/                 GPU stages run as subprocesses:
    generate.py           answers + MATH-500 evaluation (vLLM)
    entropy.py            student token entropy
    teacher_kl.py         exact per-token reverse KL to the teacher
    train.py              on-policy distillation step (TRL GKD, beta=1, lambda=0)
  dry_run.py              CPU stand-ins for the GPU stages (tests, plan checks)
conf/                     Hydra configs; experiment/ holds the four experiments of the paper
experiments/
  run_all.sh              reproduces the question bank and all 12 runs
  aggregate_results.py    computes all summary metrics from results/runs/
results/
  runs/*/metrics.jsonl    per-run metrics of the 12 runs (enough for every table)
  summary.json            aggregated results across all 12 runs
tests/                    unit, end-to-end (dry run), and results verification tests
EXPERIMENTS.md            record of all 12 runs and main results table
```

## Setup

```bash
uv sync --extra train        # Python 3.12, CUDA 13 wheels (torch 2.11, vLLM 0.26, TRL 1.10)
uv pip install pytest
```

## Reproduce

```bash
bash experiments/run_all.sh                                # 2 x 80 GB GPUs; resumable
python experiments/aggregate_results.py --runs-dir outputs/runs --full
```

Rebuilding the summary table only needs the committed metrics:
`python experiments/aggregate_results.py --runs-dir results/runs --out /tmp/summary.json`.

## One experiment

```bash
python -m apod.pipeline +experiment=question_entropy                       # real run
python -m apod.pipeline +experiment=question_entropy driver.dry_run=true \
    output_dir=/tmp/plan tracking.mode=disabled                            # CPU plan check
```

Experiments: `answer_level` (standard OPD and answer-level rules), `question_kl`,
`question_entropy`, `correctness`. Every run resumes where it stopped.

## Tests

```bash
CUDA_VISIBLE_DEVICES= python -m pytest -q -p no:anyio tests
```

`tests/test_results.py` checks that `results/summary.json` matches what
`experiments/aggregate_results.py` computes from `results/runs/`.

## License

This project is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
