"""Speed protocol: what is timed, skipped cells, training step, report."""

from __future__ import annotations

import pytest
import torch

from fake_generation import batch_of
from fake_qwen import FakeForCausalLM
from looped_qwen import LoopConfig, LoopedQwen
from looped_qwen.logging_utils import RunLogger, read_jsonl
from looped_qwen.speed import (
    Grid, add_ratios, measure_generation, measure_train_step, recompute_positions, run_generation_grid,
    synthetic_prompts, write_speed_report,
)


def _engine(prefill: float, per_step: float):
    def generate(prompts, new_tokens):
        return batch_of(["x"] * len(prompts), new_tokens, seconds=prefill + per_step * (new_tokens - 1))

    return generate


def test_prefill_and_decoding_are_separated() -> None:
    row = measure_generation(_engine(0.5, 0.01), [[1, 2]] * 4, new_tokens=11)
    assert row["prefill_seconds"] == pytest.approx(0.5)
    assert row["ms_per_step"] == pytest.approx(10.0)
    assert row["tokens_per_second"] == pytest.approx(4 * 11 / 0.6)


def test_short_answers_void_the_timing() -> None:
    with pytest.raises(RuntimeError, match="timing is void"):
        measure_generation(lambda prompts, n: batch_of(["x"], 1), [[1]], new_tokens=5)


def test_prompts_are_reproducible_and_share_no_prefix() -> None:
    prompts = synthetic_prompts(8, 16, 1000, seed=0)
    assert prompts == synthetic_prompts(8, 16, 1000, seed=0)
    assert {len(p) for p in prompts} == {16} and len({tuple(p[:3]) for p in prompts}) == 8


def test_grid_logs_measured_and_skipped_cells(tmp_path) -> None:
    logger = RunLogger("speed", tmp_path)
    grid = Grid((1, 4), (8,), new_tokens=4, repeats=2)
    limit = recompute_positions(1, 8, 4)
    assert limit == 8 + 9 + 10 + 11
    rows = run_generation_grid(logger, "hf", "k2", 2, _engine(0.1, 0.01), grid, 100, max_positions=limit)
    assert [r["batch_size"] for r in rows] == [1]
    assert "**Skipped:** hf / k2 / batch 4" in (logger.dir / "notes.md").read_text()
    assert run_generation_grid(logger, "hf", "k2", 2, _engine(0, 0), grid, 100, out_of_time=lambda: True) == []


def test_train_step_leaves_the_model_clean() -> None:
    model = FakeForCausalLM()
    wrapper = LoopedQwen(model, LoopConfig(4, 4, 2, 0.5))
    before = [p.clone() for p in model.parameters()]
    calls = model.model.layers[4].calls
    row = measure_train_step(model, wrapper, LoopConfig(4, 4, 2, 0.5), 2, 12, 32, repeats=2)
    assert row["seconds"] > 0 and row["peak_memory_gb"] is None
    assert model.model.layers[4].calls - calls == 2 * 3  # two passes, warm-up included
    assert wrapper.collect_stats and all(p.grad is None for p in model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_report(tmp_path) -> None:
    logger = RunLogger("speed", tmp_path)
    grid = Grid((1, 8, 32), (128, 512), new_tokens=8, repeats=1)
    rows = []
    for name, step in (("baseline-cache", 0.01), ("K2", 0.012), ("K3", 0.014)):
        rows += run_generation_grid(logger, "sglang", name, 1, _engine(0.05, step), grid, 100)
    reference = "sglang baseline-cache"
    ratios = {(r["config"], r["batch_size"]): r["speedup"] for r in add_ratios(rows, reference)}
    assert ratios["baseline-cache", 8] == 1.0
    assert ratios["K2", 8] == pytest.approx((0.05 + 0.07) / (0.05 + 0.084))
    write_speed_report(logger, rows, {"generation": reference})
    assert {p.stem for p in logger.figures_dir.glob("*.png")} == {
        "generation_tokens_per_second", "generation_ms_per_step", "generation_prefill_seconds", "generation_speedup",
    }
    assert "| sglang K2 | 8 | 128 |" in (logger.dir / "notes.md").read_text()
    assert len(read_jsonl(logger.dir / "metrics.jsonl")) == 18
