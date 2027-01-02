# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.vllm.benchmarking.summarize_spec_bench import (
    aggregate_spec_results,
    format_summary_table,
)


def _create_mock_result(
    path: Path,
    duration: float,
    acceptance_rate: float | None = None,
    completed: int = 100,
    output_throughput: float = 250.0,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "duration": duration,
        "completed": completed,
        "output_throughput": output_throughput,
    }
    if acceptance_rate is not None:
        data["spec_decode_acceptance_rate"] = acceptance_rate
    with open(path, "w") as f:
        json.dump(data, f)


def test_summarize_spec_bench_single_rep(tmp_path: Path):
    results_dir = tmp_path / "results"
    # BS=1: K=0, K=1, K=2
    _create_mock_result(results_dir / "bs1" / "k0_rep1.json", duration=100.0)
    _create_mock_result(
        results_dir / "bs1" / "k1_rep1.json", duration=80.0, acceptance_rate=75.0
    )
    _create_mock_result(
        results_dir / "bs1" / "k2_rep1.json", duration=50.0, acceptance_rate=60.0
    )

    summary = aggregate_spec_results(results_dir)
    assert 1 in summary
    bs1_summary = summary[1]

    # K=0 baseline
    assert bs1_summary[0]["e2e_s"] == 100.0
    assert bs1_summary[0]["speedup"] == 1.0
    assert bs1_summary[0]["acceptance_rate"] is None

    # K=1
    assert bs1_summary[1]["e2e_s"] == 80.0
    assert bs1_summary[1]["speedup"] == 1.25
    assert bs1_summary[1]["acceptance_rate"] == 0.75

    # K=2
    assert bs1_summary[2]["e2e_s"] == 50.0
    assert bs1_summary[2]["speedup"] == 2.0
    assert bs1_summary[2]["acceptance_rate"] == 0.60

    table_text = format_summary_table(summary)
    assert "TPU — max_num_seqs = 1" in table_text
    assert "1.25" in table_text
    assert "75.00%" in table_text
    assert "2.00" in table_text
    assert "60.00%" in table_text


def test_summarize_spec_bench_multi_rep(tmp_path: Path):
    results_dir = tmp_path / "results"
    # BS=1: K=0 (reps: 90, 110 -> mean 100), K=1 (reps: 45, 55 -> mean 50)
    _create_mock_result(results_dir / "bs1" / "k0_rep1.json", duration=90.0)
    _create_mock_result(results_dir / "bs1" / "k0_rep2.json", duration=110.0)
    _create_mock_result(
        results_dir / "bs1" / "k1_rep1.json", duration=45.0, acceptance_rate=80.0
    )
    _create_mock_result(
        results_dir / "bs1" / "k1_rep2.json", duration=55.0, acceptance_rate=82.0
    )

    summary = aggregate_spec_results(results_dir)
    bs1_summary = summary[1]

    assert bs1_summary[0]["e2e_s"] == 100.0
    assert bs1_summary[1]["e2e_s"] == 50.0
    assert bs1_summary[1]["speedup"] == 2.0
    assert round(bs1_summary[1]["acceptance_rate"], 4) == 0.81


def test_summarize_spec_bench_multi_batch(tmp_path: Path):
    results_dir = tmp_path / "results"
    # BS=1
    _create_mock_result(results_dir / "bs1" / "k0_rep1.json", duration=100.0)
    _create_mock_result(
        results_dir / "bs1" / "k1_rep1.json", duration=80.0, acceptance_rate=70.0
    )
    # BS=4 (independent baseline)
    _create_mock_result(results_dir / "bs4" / "k0_rep1.json", duration=30.0)
    _create_mock_result(
        results_dir / "bs4" / "k1_rep1.json", duration=20.0, acceptance_rate=70.0
    )

    summary = aggregate_spec_results(results_dir)
    assert 1 in summary
    assert 4 in summary

    # BS=4 speedup relative to BS=4's K=0
    assert summary[4][0]["e2e_s"] == 30.0
    assert summary[4][1]["e2e_s"] == 20.0
    assert summary[4][1]["speedup"] == 1.5

    table_text = format_summary_table(summary)
    assert "TPU — max_num_seqs = 1" in table_text
    assert "TPU — max_num_seqs = 4" in table_text


def test_summarize_spec_bench_keeps_zero_values(tmp_path: Path):
    """A field that is present with value 0 must not fall back to an alias key."""
    results_dir = tmp_path / "results"
    path = results_dir / "bs1" / "k0_rep1.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "duration": 0.0,
                "benchmark_duration": 99.0,
                "completed": 0,
                "output_throughput": 0.0,
                "output_token_throughput": 123.0,
            }
        )
    )

    summary = aggregate_spec_results(results_dir)

    assert summary[1][0]["e2e_s"] == 0.0
    assert summary[1][0]["output_throughput"] == 0.0


def test_summarize_spec_bench_completed_is_int(tmp_path: Path):
    """`completed` is a request count: report the fewest completed across reps."""
    results_dir = tmp_path / "results"
    _create_mock_result(results_dir / "bs1" / "k0_rep1.json", 100.0, completed=99)
    _create_mock_result(results_dir / "bs1" / "k0_rep2.json", 100.0, completed=100)

    summary = aggregate_spec_results(results_dir)

    assert summary[1][0]["completed"] == 99
    assert isinstance(summary[1][0]["completed"], int)


def test_summarize_spec_bench_low_acceptance_rate_percentage(tmp_path: Path):
    """vLLM reports the acceptance rate in percent (0-100), so rates <= 1.0 are
    still percentages (0.8% and 1.0%), not ratios (80% and 100%)."""
    results_dir = tmp_path / "results"
    _create_mock_result(results_dir / "bs1" / "k0_rep1.json", duration=100.0)
    _create_mock_result(
        results_dir / "bs1" / "k1_rep1.json", duration=99.0, acceptance_rate=0.8
    )
    _create_mock_result(
        results_dir / "bs1" / "k2_rep1.json", duration=98.0, acceptance_rate=1.0
    )

    summary = aggregate_spec_results(results_dir)
    table_text = format_summary_table(summary)

    assert round(summary[1][1]["acceptance_rate"], 6) == 0.008
    assert round(summary[1][2]["acceptance_rate"], 6) == 0.01
    assert "0.80%" in table_text
    assert "1.00%" in table_text


def _write_reps(results_dir: Path, bs: int, reps_by_k: dict[int, list[Any]]) -> None:
    bs_dir = results_dir / f"bs{bs}"
    bs_dir.mkdir(parents=True, exist_ok=True)
    for k, reps in reps_by_k.items():
        for rep, item in enumerate(reps, start=1):
            path = bs_dir / f"k{k}_rep{rep}.json"
            if isinstance(item, bytes):
                path.write_bytes(item)
            else:
                payload = item if isinstance(item, dict) else {"duration": item}
                path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize(
    ("k0_reps", "expected_k0_e2e"),
    [
        pytest.param([], None, id="missing-k0"),
        pytest.param([b"{invalid json"], None, id="corrupt-k0"),
        pytest.param([0.0], 0.0, id="zero-k0"),
        pytest.param([{"completed": 0}], 0.0, id="missing-duration"),
        pytest.param([True], 0.0, id="bool"),
        pytest.param([b'{"duration": NaN}'], 0.0, id="nan"),
        pytest.param([b'{"duration": Infinity}'], 0.0, id="inf"),
        pytest.param(["4.0"], 0.0, id="numeric-string"),
        pytest.param([4.0, 0.0], 2.0, id="mixed-zero"),
        pytest.param([4.0, {"completed": 100}], 4.0, id="mixed-missing"),
        pytest.param([4.0, -1.0], 1.5, id="mixed-negative"),
        pytest.param([4.0, "abc"], 4.0, id="mixed-invalid-string"),
    ],
)
def test_summarize_spec_bench_invalid_k0_speedup_is_none(
    tmp_path: Path, k0_reps: list[Any], expected_k0_e2e: float | None
):
    """Absent or invalid K=0 yields None speedup for the batch and finite JSON."""
    results_dir = tmp_path / "results"
    _write_reps(results_dir, 1, {0: k0_reps, 1: [4.0]})

    summary = aggregate_spec_results(results_dir)
    expected_keys = {1} if expected_k0_e2e is None else {0, 1}
    expected_e2e = {1: 4.0} if expected_k0_e2e is None else {0: expected_k0_e2e, 1: 4.0}
    assert {k: v["speedup"] for k, v in summary[1].items()} == dict.fromkeys(
        expected_keys
    )
    assert {k: v["e2e_s"] for k, v in summary[1].items()} == expected_e2e
    json.dumps(summary, allow_nan=False)


def test_summarize_spec_bench_isolation_and_table_rendering(tmp_path: Path):
    """Invalid rows stay isolated within/across batch sizes and render '-'."""
    results_dir = tmp_path / "results"
    _write_reps(results_dir, 1, {0: [4.0], 1: [4.0, 0.0], 2: [8.0]})
    _write_reps(results_dir, 2, {1: [4.0]})

    summary = aggregate_spec_results(results_dir)
    assert {k: v["speedup"] for k, v in summary[1].items()} == {0: 1.0, 1: None, 2: 0.5}
    assert {k: v["e2e_s"] for k, v in summary[1].items()} == {0: 4.0, 1: 2.0, 2: 8.0}
    assert summary[2][1]["speedup"] is None
    json.dumps(summary, allow_nan=False)

    bs1_text, bs2_text = format_summary_table(summary).split("max_num_seqs = 2")
    bs1_cells = {
        int(parts[0]): parts[2]
        for line in bs1_text.splitlines()
        if (parts := line.split()) and parts[0].isdigit()
    }
    assert bs1_cells == {0: "1.00", 1: "-", 2: "0.50"}
    assert "1                  4.00       -" in bs2_text


def test_summarize_spec_bench_large_mean_and_ratio_overflow(tmp_path: Path):
    """Large-float means stay finite; only an overflowing ratio becomes None."""
    results_dir = tmp_path / "results"
    _write_reps(results_dir, 1, {0: [1e308, 1e308], 1: [1e308], 2: [1e-308]})

    summary = aggregate_spec_results(results_dir)
    assert {k: v["speedup"] for k, v in summary[1].items()} == {0: 1.0, 1: 1.0, 2: None}
    assert {k: v["e2e_s"] for k, v in summary[1].items()} == {
        0: 1e308,
        1: 1e308,
        2: 0.0,
    }
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize(
    ("k0_durations", "k1_durations", "expected_e2e", "expected_speedup"),
    [
        pytest.param(
            [0.012, 0.016], [0.004, 0.008], (0.01, 0.01), 2.33, id="multi-rep-ms"
        ),
        pytest.param([0.004], [0.002], (0.0, 0.0), 2.0, id="sub-centisecond"),
    ],
)
def test_summarize_spec_bench_speedup_uses_unrounded_mean(
    tmp_path: Path,
    k0_durations: list[float],
    k1_durations: list[float],
    expected_e2e: tuple[float, float],
    expected_speedup: float,
):
    """Speedup uses unrounded mean durations before rounding to two decimals."""
    results_dir = tmp_path / "results"
    _write_reps(results_dir, 1, {0: k0_durations, 1: k1_durations})

    summary = aggregate_spec_results(results_dir)
    assert (summary[1][0]["e2e_s"], summary[1][1]["e2e_s"]) == expected_e2e
    assert summary[1][0]["speedup"] == 1.0
    assert summary[1][1]["speedup"] == expected_speedup
