"""SFT of the looped window on CPU: arm parsing, data, loss mask, freezing, loop, checkpoint."""

from __future__ import annotations

import json
import math
import struct

import pytest
import torch

from fake_qwen import FakeForConditionalGeneration
from looped_qwen.benchmarks import BENCHMARKS, GSM8K_SHOTS, render_prompt
from looped_qwen.config import LoopConfig
from looped_qwen.hf_parts import resolve_text_parts
from looped_qwen.logging_utils import RunLogger, read_jsonl
from looped_qwen.looped import LoopedQwen
from looped_qwen.sft import (
    IGNORE, Encoded, MasterAdamW, SFTConfig, checkpoint_keys, clean_solution, collate, encode_example, fingerprint,
    freeze, learning_rate, resolve_arm, response_nll, save_checkpoint, select_examples, train_sft,
)
from looped_qwen.verl_run import gsm8k_row


class CharTokenizer:
    eos_token, eos_token_id = "<eos>", 1

    def __init__(self) -> None:
        self.template_calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append((messages, kwargs))
        return f"<u>{messages[0]['content']}</u><a>"

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [2 + ord(c) % 30 for c in text]}


def _records(n: int, long: tuple[int, ...] = ()):
    return [{"question": f"q{i}", "answer": "x" * (4000 if i in long else 3) + f" <<1+1=2>>2\n#### {i}"}
            for i in range(n)]


def test_arm_parsing() -> None:
    loop, window = resolve_arm("8-15:2:0.5")
    assert window == (8, 15) and loop == LoopConfig(8, 8, 2, 0.5)
    assert resolve_arm("baseline", "8-15") == (None, (8, 15))
    for bad in [("baseline", ""), ("12-15:2:0.5", "8-11"), ("12-15:1:1.0", ""), ("baseline-cache", ""),
                ("13-16:2:0.5", ""), ("nonsense", "")]:
        with pytest.raises(ValueError):
            resolve_arm(*bad)
    with pytest.raises(ValueError):
        SFTConfig(steps=5, warmup_steps=5)


def test_example_has_the_grpo_prompt_then_the_clean_solution() -> None:
    tokenizer = CharTokenizer()
    answer = "48/2 = <<48/2=24>>24 clips.\n#### 24"
    example = encode_example(tokenizer, "How many?", answer, 3)
    (messages, kwargs), = tokenizer.template_calls
    assert messages == gsm8k_row("How many?", answer, "train", 3)["prompt"]
    assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    assert clean_solution(answer) == "48/2 = 24 clips.\n#### 24"
    encode = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]
    assert example.ids[: example.prompt_length] == encode(f"<u>{messages[0]['content']}</u><a>")
    assert example.ids[example.prompt_length :] == encode(clean_solution(answer)) + [tokenizer.eos_token_id]


def test_fewshot_example_has_the_benchmark_prompt_then_the_shot_layout() -> None:
    tokenizer = CharTokenizer()
    question = " How many?\n"
    solution = "48/2 = <<48/2=24>>24 clips.\n24*100 = <<24*100=2400>>2,400 clips.\n#### 2,400"
    example = encode_example(tokenizer, question, solution, 3, "fewshot")
    assert tokenizer.template_calls == []
    bench = BENCHMARKS["gsm8k"]
    item = bench.parse({"question": question, "answer": solution}, 3)
    prompt = render_prompt(bench, item, tokenizer, "fewshot")
    assert prompt == f"{GSM8K_SHOTS}Question: How many?\nAnswer:"
    encode = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]
    target = " 48/2 = 24 clips.\n24*100 = 2,400 clips.\n#### 2400"
    assert example.ids[: example.prompt_length] == encode(prompt)
    assert example.ids[example.prompt_length :] == encode(target) + [tokenizer.eos_token_id]
    assert bench.extract(target) == item.answer
    _, _, labels = collate([example], pad_id=0)
    assert labels[0].tolist() == [IGNORE] * example.prompt_length + example.ids[example.prompt_length :]


def test_data_format_defaults_to_chat_and_reaches_the_selection() -> None:
    assert SFTConfig().data_format == "chat"
    with pytest.raises(ValueError, match="data_format"):
        SFTConfig(data_format="raw")
    tokenizer, records = CharTokenizer(), _records(8)
    config = SFTConfig(steps=2, batch_size=2, warmup_steps=1, val_size=2, max_length=4000, data_format="fewshot")
    train, held_out, _ = select_examples(tokenizer, records, config)
    assert tokenizer.template_calls == [] and len(train) == 4 and len(held_out) == 2
    for e in [*train, *held_out]:
        assert e == encode_example(tokenizer, f"q{e.index}", records[e.index]["answer"], e.index, "fewshot")


def test_selection_is_deterministic_keeps_held_out_apart_and_drops_overlong() -> None:
    config = SFTConfig(steps=3, batch_size=2, warmup_steps=1, val_size=2, max_length=2000)
    records = _records(12, long=(1, 5))
    train, held_out, overlong = select_examples(CharTokenizer(), records, config)
    again = select_examples(CharTokenizer(), records, config)[0]
    assert fingerprint(train) == fingerprint(again) and len(train) == 6
    assert [e.index for e in held_out] == [0] and min(e.index for e in train) >= 2
    assert 5 not in {e.index for e in train} and overlong >= 1
    with pytest.raises(ValueError, match="usable"):
        select_examples(CharTokenizer(), records[:6], config)


def test_labels_cover_the_response_only() -> None:
    ids, mask, labels = collate([Encoded(0, [5, 6, 7, 1], 2), Encoded(1, [8, 9], 1)], pad_id=0)
    assert ids.tolist() == [[5, 6, 7, 1], [8, 9, 0, 0]]
    assert mask.tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]
    assert labels.tolist() == [[IGNORE, IGNORE, 7, 1], [IGNORE, 9, IGNORE, IGNORE]]


@pytest.mark.parametrize("loop", [None, LoopConfig(4, 4, 2, 0.5)])
def test_loss_is_the_response_next_token_nll(loop) -> None:
    torch.manual_seed(0)
    model = FakeForConditionalGeneration()
    wrapper = LoopedQwen(model, LoopConfig(0, 4, 1, 1.0))
    batch = collate([Encoded(0, [5, 6, 7, 8, 1], 3), Encoded(1, [8, 9, 3], 1)], pad_id=0)
    got = response_nll(wrapper, loop, batch, rows=3)
    hidden = wrapper.hidden_states(batch[0], batch[1], config=loop, baseline=loop is None)
    logp = model.lm_head(hidden).log_softmax(-1)
    want = -(logp[0, 2, 8] + logp[0, 3, 1] + logp[1, 0, 9] + logp[1, 1, 3])
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize("train_all", [False, True])
def test_freezing(train_all) -> None:
    model = FakeForConditionalGeneration()
    trainable = freeze(model, resolve_text_parts(model), (4, 7), train_all)
    assert set(trainable) == {n for n, p in model.named_parameters() if p.requires_grad}
    if train_all:
        assert "lm_head.weight" in trainable and not any(n.startswith("model.visual") for n in trainable)
    else:
        assert set(trainable) == {f"model.language_model.layers.{i}.proj.{p}"
                                  for i in range(4, 8) for p in ("weight", "bias")}


def test_fp32_master_keeps_updates_that_bf16_would_round_away() -> None:
    parameter = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    optimizer = MasterAdamW([parameter], lr=1e-3, weight_decay=0.0)
    for _ in range(10):
        parameter.grad = torch.ones_like(parameter)
        optimizer.step(1e-3, 100.0)
    assert optimizer.master[0].mean().item() == pytest.approx(0.99, abs=1e-4)
    assert parameter[0].item() < 1.0 and parameter.grad is None


def test_learning_rate_warms_up_then_decays() -> None:
    config = SFTConfig(steps=110, warmup_steps=10, lr=1e-5)
    rates = [learning_rate(s, config) for s in range(110)]
    assert rates[0] == pytest.approx(1e-6) and rates[9] == rates[10] == pytest.approx(1e-5)
    assert 0 < rates[-1] < 1e-7 and rates[10:] == sorted(rates[10:], reverse=True)


def _examples(n: int):
    generator = torch.Generator().manual_seed(1)
    return [Encoded(i, torch.randint(2, 32, (10 + i % 3,), generator=generator).tolist(), 6) for i in range(n)]


def _train(tmp_path, loop, micro: int = 4, **kwargs):
    torch.manual_seed(0)
    model = FakeForConditionalGeneration()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    config = SFTConfig(steps=4, batch_size=4, micro_batch_size=micro, warmup_steps=1, lr=1e-2, val_size=2,
                       gradient_checkpointing=False)
    logger = RunLogger("sft", tmp_path)
    done = train_sft(model, loop, (4, 7), _examples(16), _examples(2), config, logger, pad_id=0, **kwargs)
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    return model, changed, read_jsonl(logger.dir / "metrics.jsonl"), done


@pytest.mark.parametrize("loop", [None, LoopConfig(4, 4, 2, 0.5)])
def test_training_changes_the_window_only_and_logs_every_step(tmp_path, loop) -> None:
    _, changed, metrics, done = _train(tmp_path, loop)
    assert done == 4
    assert changed == {f"model.language_model.layers.{i}.proj.{p}" for i in range(4, 8) for p in ("weight", "bias")}
    steps = [m for m in metrics if m["kind"] == "sft_step"]
    assert [m["step"] for m in steps] == [1, 2, 3, 4]
    assert all(math.isfinite(m[k]) for m in steps for k in ("loss", "lr", "grad_norm", "tokens_per_second"))
    assert ("iter2_update_rel" in steps[0]) == (loop is not None)
    assert [m["step"] for m in metrics if m["kind"] == "sft_val"] == [0, 4]


def test_micro_batches_give_the_same_update(tmp_path) -> None:
    loop = LoopConfig(4, 4, 2, 0.5)
    whole, _, first, _ = _train(tmp_path / "a", loop)
    split, _, second, _ = _train(tmp_path / "b", loop, micro=1)
    losses = [[m["loss"] for m in run if m["kind"] == "sft_step"] for run in (first, second)]
    assert losses[0] == pytest.approx(losses[1], rel=1e-4)
    for a, b in zip(whole.parameters(), split.parameters()):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_time_limit_stops_between_steps(tmp_path) -> None:
    calls = iter([False, False, True])
    assert _train(tmp_path, None, out_of_time=lambda: next(calls))[3] == 2


def _safetensors(path, names) -> None:
    header = json.dumps({"__metadata__": {}, **{n: {} for n in names}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)


class Saver:
    def __init__(self, names) -> None:
        self.names = names

    def save_pretrained(self, directory) -> None:
        _safetensors(directory / "model.safetensors", self.names)
        (directory / "config.json").write_text("{}")


def test_checkpoint_is_complete_and_keeps_the_tensor_names(tmp_path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _safetensors(source / "model-00001-of-00001.safetensors", ["a", "b"])
    (source / "model.safetensors.index.json").write_text("{}")
    (source / "tokenizer.json").write_text("{}")
    save_checkpoint(Saver(["a", "b"]), source, tmp_path / "out", tmp_path / "scratch", 110)
    out = tmp_path / "out"
    assert {p.name for p in out.iterdir()} == {"model.safetensors", "config.json", "tokenizer.json", "COMPLETE"}
    assert checkpoint_keys(out) == {"a", "b"} and (out / "COMPLETE").read_text() == "110\n"
    with pytest.raises(RuntimeError, match="tensor names"):
        save_checkpoint(Saver(["a"]), source, tmp_path / "bad", tmp_path / "scratch2", 110)
    assert (tmp_path / "bad" / "model.safetensors").exists() and not (tmp_path / "bad" / "COMPLETE").exists()
    save_checkpoint(Saver(["a", "b", "lm_head.weight"]), source, tmp_path / "tied", tmp_path / "scratch3", 1)


def test_checkpoint_may_leave_out_the_whole_mtp_head_only(tmp_path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    head = ["mtp.fc.weight", "mtp.layers.0.mlp.up_proj.weight"]
    _safetensors(source / "model.safetensors", ["a", "b", *head])

    def save(names, run):
        return save_checkpoint(Saver(names), source, tmp_path / run, tmp_path / f"{run}-scratch", 2)

    assert save(["a", "b"], "without") == head
    assert (tmp_path / "without" / "COMPLETE").exists()
    assert save(["a", "b", *head], "with") == []
    wrong = {
        "other_missing": ["a"],
        "extra": ["a", "b", "c"],
        "partial_head": ["a", "b", head[0]],
        "new_head_tensor": ["a", "b", *head, "mtp.new.weight"],
        "renamed_head": ["a", "b", "model.mtp.fc.weight"],
    }
    for run, names in wrong.items():
        with pytest.raises(RuntimeError, match="tensor names"):
            save(names, run)
        assert not (tmp_path / run / "COMPLETE").exists()
