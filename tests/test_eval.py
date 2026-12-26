"""End-to-end check of the evaluation pipeline on the fake model (no transformers needed)."""

from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F

from fake_qwen import FakeForCausalLM
from looped_qwen.eval import DEFAULT_TEXT, build_grid, chunked_nll, format_table, run_grid


class CharTokenizer:
    def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = False) -> dict:
        return {"input_ids": torch.tensor([[ord(c) % 32 for c in text]])}


def test_chunked_nll_matches_full_cross_entropy() -> None:
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 50, bias=False)
    hidden = torch.randn(1, 37, 8)
    ids = torch.randint(0, 50, (1, 37))
    total, n = chunked_nll(hidden, head, ids, row_chunk=5)
    expected = F.cross_entropy(head(hidden[0, :-1]), ids[0, 1:], reduction="sum").item()
    assert n == 36
    assert math.isclose(total, expected, rel_tol=1e-5)


def test_build_grid_size() -> None:
    grid = build_grid(["8-11", "12-15"], [1, 2, 3], [0.3, 0.5, 0.7, 1.0])
    assert len(grid) == 24
    assert {c.start_layer for c in grid} == {8, 12}


def test_run_grid_on_fake_model() -> None:
    torch.manual_seed(0)
    model = FakeForCausalLM(num_layers=12)
    rows = []
    report = run_grid(
        model, CharTokenizer(), DEFAULT_TEXT, windows=["0-3", "4-7"], iterations=[1, 2],
        alphas=[0.5, 1.0], max_length=16, max_chunks=3, on_result=rows.append,
    )
    assert rows == [report["baseline"], *report["results"]]
    assert report["num_chunks"] == 3
    assert all(v == 0.0 for v in report["parity_max_abs_diff"].values())
    assert len(report["results"]) == 8
    identity = [r for r in report["results"] if r["iterations"] == 1 and r["alpha"] == 1.0]
    assert all(r["ppl"] == report["baseline"]["ppl"] for r in identity)
    json.dumps(report)  # serialisable
    assert "baseline" in format_table(report)
