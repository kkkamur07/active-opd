"""Verify that results/summary.json matches what experiments/aggregate_results.py
computes from the committed per-run metrics (results/runs/)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("aggregate_results", ROOT / "experiments" / "aggregate_results.py")
assert _spec is not None and _spec.loader is not None
aggregate_results = importlib.util.module_from_spec(_spec)
sys.modules["aggregate_results"] = aggregate_results
_spec.loader.exec_module(aggregate_results)

PAPER_PATH = ROOT / "paper" / "main.tex"
PAPER = PAPER_PATH.read_text() if PAPER_PATH.exists() else ""
COMPUTED = aggregate_results.compute(ROOT / "results" / "runs", full=False)


def _mean_sd_pairs() -> set[tuple[float, float]]:
    pairs: set[tuple[float, float]] = set()
    for table in ("mean_over_steps_15_60", "final_checkpoint_step_60"):
        for entry in COMPUTED[table].values():
            for value in entry.values():
                if isinstance(value, dict) and "mean" in value and "sd" in value:
                    pairs.add((abs(value["mean"]), value["sd"]))
    bench_path = ROOT / "results" / "bench_eval" / "summary.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text())
        for table in (
            "gsm8k_mean_over_steps_15_60",
            "minerva_mean_over_steps_15_60",
            "gsm8k_step_60",
            "minerva_step_60",
        ):
            for entry in bench.get(table, {}).values():
                for value in entry.values():
                    if isinstance(value, dict) and "mean" in value and "sd" in value:
                        pairs.add((abs(value["mean"]), value["sd"]))
    return pairs


@pytest.mark.skipif(not PAPER_PATH.exists(), reason="paper/main.tex not present")
def test_every_mean_sd_in_the_paper_is_computed() -> None:
    printed = {(abs(float(m)), float(s)) for m, s in re.findall(r"([+-]?\d+\.\d\d) \\pm (\d+\.\d\d)", PAPER)}
    assert len(printed) > 40
    assert printed <= _mean_sd_pairs(), sorted(printed - _mean_sd_pairs())


@pytest.mark.skipif(not PAPER_PATH.exists(), reason="paper/main.tex not present")
def test_per_seed_table_matches() -> None:
    table = COMPUTED["mean_over_steps_15_60"]
    rows = re.findall(r"^(.+?) & \$([+-]\d\.\d\d)\$ & \$([+-]\d\.\d\d)\$ & \$([+-]\d\.\d\d)\$ \\\\$", PAPER, re.M)
    assert len(rows) == 12
    computed = {tuple(e["avg4_delta_per_seed"]) for arm, e in table.items() if arm != aggregate_results.BASELINE}
    assert {tuple(float(v) for v in row[1:]) for row in rows} == computed


def test_committed_numbers_are_current() -> None:
    committed = json.loads((ROOT / "results" / "summary.json").read_text())
    for key, value in COMPUTED.items():
        assert committed[key] == value, key
