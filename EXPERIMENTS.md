# Experiments

Record of the 12 runs reported in the paper. All accuracies are MATH-500 strict `avg@4` (%) at the 8,192-token cap unless stated otherwise.

- **Models:** Qwen3.5-2B (student) and Qwen3.5-9B (frozen teacher), thinking mode.
- **Data:** OpenThoughts-derived competition-math set (`siyanzhao/Openthoughts_math_30k_opsd`); evaluation on all 500 MATH-500 problems with 4 answers each.
- **Shared budget:** 60 optimizer steps, 4 refreshes of 15 steps, 480 rollouts trained per refresh (effective batch 32), peak LR `3.1623e-6` (3 warmup steps, cosine decay to `0.1x`), bf16, 8,192-token cap.
- **Seeds:** 42 / 1042 / 2042 with disjoint questions per seed. Hardware: 2x NVIDIA A100 80GB GPUs.
- **Configs:** `conf/experiment/{answer_level,question_kl,question_entropy,correctness}.yaml`; reproduce with `experiments/run_all.sh`.

## Runs

| Run directories | Rules (arms) | Granularity | Status |
|---|---|---|---|
| `answer-level-s{1,2,3}` | `random` (standard OPD), `kl_high`, `kl_mid`, `kl_low`, `ent_top4` | Rollout level (120 q × 12, keep 4/q) | 3 seeds |
| `question-kl-s{1,2,3}` | `qkl_high`, `qkl_mid`, `qkl_low` | Question level (360 q × 4, keep 120 q) | 3 seeds |
| `question-entropy-s{1,2,3}` | `qent1_high` | Question level, 1-rollout student entropy | 3 seeds |
| `correctness-s{1,2,3}` | `t_right_s_wrong`, `both_right`, `mixed`, `both_wrong` | Question level, correctness group (120 q × 4) | 3 seeds |

## Main results (steps 15–60, mean ± SD over 3 seeds)

Source: `results/summary.json` (recomputed from `results/runs/` via `experiments/aggregate_results.py`).

| Rule | avg@4 | Δ avg@4 vs OPD | Δ pass@4 vs OPD |
|---|---:|---:|---:|
| Standard OPD (`random`) | 42.58 ± 0.37 | — | — |
| Teacher only (`t_right_s_wrong`) | 43.80 ± 0.61 | +1.22 ± 0.31 | +1.77 ± 0.18 |
| Rev. KL high (question) | 43.67 ± 0.55 | +1.09 ± 0.84 | +1.68 ± 0.55 |
| Entropy high, 1 rollout (question) | 43.65 ± 0.30 | +1.08 ± 0.26 | +1.38 ± 0.40 |
| Both solve (`both_right`) | 43.49 ± 0.28 | +0.91 ± 0.16 | +1.20 ± 0.25 |
| Mixed (`mixed`) | 42.85 ± 0.40 | +0.28 ± 0.18 | +1.18 ± 0.50 |
| Rev. KL middle (question) | 42.33 ± 0.24 | -0.25 ± 0.13 | +0.55 ± 0.39 |
| Rev. KL low (question) | 41.52 ± 0.92 | -1.06 ± 1.10 | -0.57 ± 0.91 |
| Neither solves (`both_wrong`) | 41.32 ± 0.63 | -1.26 ± 0.90 | -0.90 ± 0.52 |
| Rev. KL high (rollout) | 42.31 ± 0.46 | -0.27 ± 0.10 | +0.25 ± 0.48 |
| Rev. KL middle (rollout) | 42.57 ± 0.31 | -0.01 ± 0.47 | +0.48 ± 0.19 |
| Rev. KL low (rollout) | 42.45 ± 0.77 | -0.13 ± 0.49 | +0.43 ± 0.64 |
| Entropy high (rollout) | 42.45 ± 0.17 | -0.13 ± 0.20 | +0.25 ± 0.40 |

## Reproduction artifacts

- Per-run metrics for all 12 runs: `results/runs/*/metrics.jsonl`.
- Aggregated summary metrics: `results/summary.json` (`python experiments/aggregate_results.py --runs-dir results/runs`).
- Full reproduction script: `experiments/run_all.sh`.
