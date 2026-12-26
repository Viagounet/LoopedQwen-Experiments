"""Generators on the tiny model: cache-free loop, HF wrapper, sampling, SGLang wrapper, parity."""

from __future__ import annotations

import json
import os
import pickle
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fake_generation import FakeTokenizer
from fake_qwen import FakeForCausalLM, reference_looped_hidden
from looped_qwen import LoopConfig, LoopedQwen
from looped_qwen.generate import GenerationSettings, generate_cached, generate_recompute, left_pad, sample_next
from looped_qwen.parity import compare_logprobs, token_logprobs, verdict
from looped_qwen.sglang_backend import (
    KERNEL_BACKENDS, engine_kwargs, generate_sglang, greedy_with_logprobs, open_engine, peak_host_memory_gib,
)

LOOP = LoopConfig(4, 4, iterations=2, alpha=0.5)
PROMPTS = [[1, 2, 3, 4], [9, 8, 7, 6], [5, 5, 5, 5]]


@pytest.fixture
def wrapper() -> LoopedQwen:
    torch.manual_seed(3)
    return LoopedQwen(FakeForCausalLM(), LOOP)


def _greedy_reference(wrapper, prompt, steps, alphas):
    ids = list(prompt)
    with torch.no_grad():
        for _ in range(steps):
            hidden = reference_looped_hidden(wrapper.model.model, torch.tensor([ids]), 4, 4, alphas)
            ids.append(int(wrapper.lm_head(hidden[0, -1]).argmax()))
    return ids[len(prompt):]


@pytest.mark.parametrize("config, alphas", [(LOOP, (0.5, 0.5)), (None, (1.0,))])
def test_recompute_matches_the_reference(wrapper, config, alphas) -> None:
    out = generate_recompute(wrapper, FakeTokenizer(), PROMPTS, GenerationSettings(max_new_tokens=5), config)
    assert [g.token_ids for g in out.generations] == [_greedy_reference(wrapper, p, 5, alphas) for p in PROMPTS]
    assert {g.finish_reason for g in out.generations} == {"length"}
    assert (out.steps, out.new_tokens) == (5, 15)
    assert out.positions_processed == 3 * sum(range(4, 9))
    assert out.loop_iterations == len(alphas)
    assert len(out.iteration_stats) == (2 if config else 0)


def test_finished_rows_leave_the_batch_without_changing_the_others(wrapper) -> None:
    free = [_greedy_reference(wrapper, p, 6, LOOP.alphas) for p in PROMPTS]
    stop = free[0][1]
    out = generate_recompute(
        wrapper, FakeTokenizer(), PROMPTS, GenerationSettings(max_new_tokens=6, stop_token_ids=(stop,)), LOOP
    )
    for generation, tokens in zip(out.generations, free):
        cut = tokens[: tokens.index(stop) + 1] if stop in tokens else tokens
        assert generation.token_ids == cut
        assert generation.finish_reason == ("stop" if stop in tokens else "length")


def test_stop_string_is_removed_from_the_text(wrapper) -> None:
    tokenizer = FakeTokenizer()
    text = tokenizer.decode(_greedy_reference(wrapper, PROMPTS[0], 6, LOOP.alphas))
    assert text
    stop = text[-1]
    out = generate_recompute(
        wrapper, tokenizer, PROMPTS[:1], GenerationSettings(max_new_tokens=6, stop_strings=(stop,)), LOOP
    )
    assert out.generations[0].text == text[: text.index(stop)]
    assert out.generations[0].finish_reason == "stop"


def test_sampling_and_settings() -> None:
    logits = torch.tensor([[0.0, 5.0, 4.9, -9.0]]).repeat(200, 1)
    assert set(sample_next(logits, GenerationSettings(), None).tolist()) == {1}
    generator = torch.Generator().manual_seed(0)
    assert set(sample_next(logits, GenerationSettings(temperature=1.0, top_p=0.9), generator).tolist()) == {1, 2}
    assert set(sample_next(logits, GenerationSettings(temperature=1.0, top_p=0.1), generator).tolist()) == {1}
    for bad in ({"max_new_tokens": 0}, {"temperature": -1}, {"top_p": 0}, {"ignore_eos": True, "stop_token_ids": (1,)}):
        with pytest.raises(ValueError):
            GenerationSettings(**bad)


def test_left_padding() -> None:
    ids, mask = left_pad([[1, 2, 3], [4]], 0, "cpu")
    assert ids.tolist() == [[1, 2, 3], [0, 0, 4]] and mask.tolist() == [[1, 1, 1], [0, 0, 1]]
    with pytest.raises(ValueError):
        left_pad([[1], []], 0, "cpu")


class FakeHF:
    """``generate`` returning fixed continuations, already padded like HF does."""

    def __init__(self, rows) -> None:
        self.rows, self.kwargs = rows, None

    def parameters(self):
        return iter([torch.zeros(1)])

    def generate(self, input_ids, **kwargs):
        self.kwargs = kwargs
        return torch.cat([input_ids, torch.tensor(self.rows)], dim=1)


def test_cached_generation_drops_padding() -> None:
    model = FakeHF([[1, 2, 31, 31], [3, 4, 5, 6], [7, 2, 25, 31]])
    settings = GenerationSettings(max_new_tokens=4, stop_strings=("z",), stop_token_ids=(31,))
    out = generate_cached(model, FakeTokenizer(), PROMPTS, settings, pad_id=31)
    # Row 1 ended with EOS (kept), row 3 with the stop string (the EOS after it is padding).
    assert [g.token_ids for g in out.generations] == [[1, 2, 31], [3, 4, 5, 6], [7, 2, 25]]
    assert [g.text for g in out.generations] == ["bc", "defg", "hc"]
    assert [g.finish_reason for g in out.generations] == ["stop", "length", "stop"]
    assert model.kwargs["use_cache"] is True and model.kwargs["do_sample"] is False


def test_cached_generation_with_ignored_eos_keeps_every_token() -> None:
    model = FakeHF([[31, 2]])
    out = generate_cached(model, FakeTokenizer(), PROMPTS[:1], GenerationSettings(max_new_tokens=2, ignore_eos=True), 31)
    assert out.generations[0].token_ids == [31, 2]
    assert model.kwargs["min_new_tokens"] == 2


# --- SGLang wrapper, with an engine that answers from the fake model ---------------------------


class FakeEngine:
    """Greedy answers and log-probs of the looped fake model, in SGLang's output format."""

    def __init__(self, wrapper, config) -> None:
        self.wrapper, self.config, self.params = wrapper, config, None

    def generate(self, input_ids, sampling_params, return_logprob=False, logprob_start_len=None):
        self.params = sampling_params
        outputs = []
        for prompt in input_ids:
            new = _greedy_reference(self.wrapper, prompt, sampling_params["max_new_tokens"], self.config.alphas)
            meta = {"finish_reason": {"type": "length"}}
            if return_logprob:
                tokens = prompt + new
                scored = [(lp, t, None) for lp, t in zip(token_logprobs(self.wrapper, tokens, self.config), tokens[1:])]
                meta["input_token_logprobs"] = [(None, tokens[0], None), *scored[: len(prompt) - 1]]
                meta["output_token_logprobs"] = scored[len(prompt) - 1 :]
            outputs.append({"output_ids": new, "meta_info": meta})
        return outputs


def test_sglang_generation_and_parity(wrapper) -> None:
    engine = FakeEngine(wrapper, LOOP)
    settings = GenerationSettings(max_new_tokens=4, stop_strings=("\n",), stop_token_ids=(31,))
    out = generate_sglang(engine, FakeTokenizer(), PROMPTS, settings, 2)
    hf = generate_recompute(wrapper, FakeTokenizer(), PROMPTS, GenerationSettings(max_new_tokens=4), LOOP)
    assert [g.text for g in out.generations] == [g.text for g in hf.generations]
    assert engine.params["stop"] == ["\n"] and engine.params["stop_token_ids"] == [31]

    rows = greedy_with_logprobs(engine, PROMPTS, 4)
    same, other = [], []
    for row in rows:
        for config, target in ((LOOP, same), (None, other)):
            reference = token_logprobs(wrapper, row["token_ids"], config)
            target.append(compare_logprobs(reference, row["logprobs"], row["prompt_tokens"]))
    assert verdict(same)["ok"] and verdict(same)["decode_mean"] < 1e-5
    assert not verdict(other)["ok"]  # comparing with the unlooped model must fail


def test_parity_flags_a_decode_only_drift() -> None:
    reference = [-1.0] * 10
    drifted = [-1.0] * 5 + [-1.5] * 5
    row = compare_logprobs(reference, drifted, prompt_tokens=6)
    assert (row["prefill_max"], row["decode_mean"], row["decode_tokens"]) == (0.0, 0.5, 5)
    assert not verdict([row])["ok"]


def test_sglang_failures_are_not_hidden() -> None:
    aborted = SimpleNamespace(
        generate=lambda **_: [{"output_ids": [1], "meta_info": {"finish_reason": {"type": "abort"}}}]
    )
    with pytest.raises(RuntimeError, match="abort"):
        generate_sglang(aborted, FakeTokenizer(), [[1]], GenerationSettings(max_new_tokens=1))


def test_engine_arguments() -> None:
    looped = engine_kwargs("m", LoopConfig(12, 4, 3, 0.5))
    assert json.loads(looped["json_model_override_args"])["text_config"]["num_hidden_layers"] == 32
    assert looped["disable_radix_cache"] is True
    assert engine_kwargs("m")["json_model_override_args"] == "{}"


def test_parity_and_grpo_use_the_same_kernels_without_flashinfer() -> None:
    assert KERNEL_BACKENDS.items() <= engine_kwargs("m").items() and "flashinfer" not in KERNEL_BACKENDS.values()
    config = (Path(__file__).resolve().parents[1] / "configs/verl_grpo_gsm8k.yaml").read_text()
    for name, value in KERNEL_BACKENDS.items():
        assert f"        {name}: {value}\n" in config


def test_engine_failure_raises_instead_of_killing_the_container(monkeypatch) -> None:
    killed = []
    utils = SimpleNamespace(kill_process_tree=lambda pid, include_parent: killed.append((pid, include_parent)))
    for name, module in (("sglang", SimpleNamespace()), ("sglang.srt", SimpleNamespace()), ("sglang.srt.utils", utils)):
        monkeypatch.setitem(sys.modules, name, module)
    handler = pickle.loads(pickle.dumps(engine_kwargs("m")["custom_sigquit_handler"]))  # sent to spawned processes
    previous = signal.signal(signal.SIGQUIT, handler)
    try:
        with pytest.raises(RuntimeError, match="failed during start-up"):
            signal.raise_signal(signal.SIGQUIT)
    finally:
        signal.signal(signal.SIGQUIT, previous)
    assert killed == [(os.getpid(), False)]


def test_engine_is_shut_down_after_an_error(monkeypatch) -> None:
    closed = []
    engine = SimpleNamespace(shutdown=lambda: closed.append(True))
    monkeypatch.setitem(sys.modules, "sglang", SimpleNamespace(Engine=lambda **_: engine))
    with pytest.raises(ValueError):
        with open_engine():
            raise ValueError
    assert closed == [True] and peak_host_memory_gib()["self_gib"] > 0
