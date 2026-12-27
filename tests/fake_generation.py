"""Tokenizer and generation stand-ins shared by the benchmark and speed tests."""

from __future__ import annotations

from looped_qwen.generate import Generation, GenerationBatch


class FakeTokenizer:
    """One letter per token; prompts keep their last 8 characters (the fake model is short)."""

    eos_token_id = 31
    pad_token_id = None

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        return {"input_ids": [ord(c) % 30 for c in text[-8:]]}

    unk_token_id = 29

    def apply_chat_template(self, messages, **kwargs) -> str:
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        return f"<user>{messages[0]['content']}</user><assistant><think></think>"

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|im_end|>": 30}.get(token, self.unk_token_id)

    def __len__(self) -> int:
        return 32

    def decode(self, tokens, skip_special_tokens: bool = False) -> str:
        return "".join(chr(ord("a") + t) if t < 26 else "" for t in tokens)


def batch_of(texts, new_tokens: int = 4, seconds: float = 1.0) -> GenerationBatch:
    """A finished batch with the given texts."""
    return GenerationBatch(
        generations=[Generation(t, [1] * new_tokens, 8, "stop") for t in texts],
        seconds=seconds, steps=new_tokens, positions_processed=8, loop_iterations=1,
    )
