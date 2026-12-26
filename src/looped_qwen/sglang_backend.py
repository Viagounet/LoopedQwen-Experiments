"""Offline SGLang engine for the baseline and, with ``patches/`` applied, the looped model.

``sglang`` is imported only when an engine opens. Nothing here has run on a GPU yet: check
the log-probs against HF (:mod:`looped_qwen.parity`) before trusting any score.
"""

from __future__ import annotations

import gc
import json
import os
import time
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Sequence

from .config import LoopConfig
from .generate import Generation, GenerationBatch, GenerationSettings, truncate_at_stop
from .verl_plugin import sglang_text_config_override


#: Kernels that avoid flashinfer, SGLang's default on L4 and A100, whose attention is compiled
#: with nvcc in every new container. GRPO uses the same values (configs/verl_grpo_gsm8k.yaml),
#: so that the parity check covers the kernels it runs.
KERNEL_BACKENDS = {
    "attention_backend": "triton", "linear_attn_prefill_backend": "triton", "sampling_backend": "pytorch",
}


def raise_on_engine_failure(signum: int, frame: Any) -> None:
    """SIGQUIT handler: a scheduler process that fails to start signals its parent.

    SGLang's own handler then SIGKILLs the parent too. On Modal the container exits with code
    137, reported as a memory problem and retried. An exception ends the call instead.
    """
    from sglang.srt.utils import kill_process_tree

    kill_process_tree(os.getpid(), include_parent=False)
    raise RuntimeError("an SGLang process failed during start-up; its traceback is in the output above")


def engine_kwargs(
    model_path: str,
    loop: Optional[LoopConfig] = None,
    physical_layers: int = 24,
    context_length: int = 4096,
    max_running_requests: int = 64,
    mem_fraction_static: float = 0.8,
    seed: int = 0,
    prefix_cache: bool = False,
    cuda_graph: bool = True,
) -> dict[str, Any]:
    """``sglang.Engine`` arguments; ``loop=None`` serves the unmodified model.

    The prefix (radix) cache is off by default: benchmark prompts share their few-shot
    header, so it would flatter whichever config runs with it.
    """
    override = sglang_text_config_override(loop, physical_layers) if loop else {}
    return {
        "model_path": model_path,
        "dtype": "bfloat16",
        "context_length": context_length,
        "max_running_requests": max_running_requests,
        "mem_fraction_static": mem_fraction_static,
        "random_seed": seed,
        "disable_radix_cache": not prefix_cache,
        "disable_cuda_graph": not cuda_graph,
        "json_model_override_args": json.dumps(override),
        "log_level": "error",
        "custom_sigquit_handler": raise_on_engine_failure,
        **KERNEL_BACKENDS,
    }


def peak_host_memory_gib() -> dict[str, float]:
    """Peak resident memory of this process and of its largest finished child (Linux)."""
    import resource

    return {
        "self_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "largest_child_gib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20,
    }


@contextmanager
def open_engine(**kwargs: Any) -> Iterator[Any]:
    import sglang

    engine = sglang.Engine(**kwargs)
    try:
        yield engine
    finally:
        engine.shutdown()  # kills the engine's processes and waits for them, which frees their memory
        del engine
        gc.collect()


def _sampling_params(settings: GenerationSettings) -> dict[str, Any]:
    params: dict[str, Any] = {
        "max_new_tokens": settings.max_new_tokens, "temperature": settings.temperature, "top_p": settings.top_p,
        "ignore_eos": settings.ignore_eos,
    }
    if settings.stop_strings:
        params["stop"] = list(settings.stop_strings)
    if settings.stop_token_ids and not settings.ignore_eos:
        params["stop_token_ids"] = list(settings.stop_token_ids)
    return params


def _finish_type(output: dict[str, Any]) -> str:
    reason = output["meta_info"]["finish_reason"]["type"]
    if reason not in ("stop", "length"):
        raise RuntimeError(f"SGLang request ended with {output['meta_info']['finish_reason']}")
    return reason


def generate_sglang(
    engine: Any, tokenizer: Any, prompts: Sequence[Sequence[int]], settings: GenerationSettings, loop_iterations: int = 1
) -> GenerationBatch:
    """All prompts at once; SGLang schedules them. Same result type as the HF generators."""
    ids = [list(p) for p in prompts]
    start = time.perf_counter()
    outputs = engine.generate(input_ids=ids, sampling_params=_sampling_params(settings))
    seconds = time.perf_counter() - start
    generations = []
    for prompt, output in zip(ids, outputs, strict=True):
        tokens = list(output["output_ids"])
        text, _ = truncate_at_stop(tokenizer.decode(tokens, skip_special_tokens=True), settings.stop_strings)
        generations.append(Generation(text, tokens, len(prompt), _finish_type(output)))
    return GenerationBatch(
        generations=generations,
        seconds=seconds,
        steps=max(len(g.token_ids) for g in generations),
        positions_processed=sum(g.prompt_tokens + len(g.token_ids) - 1 for g in generations),
        loop_iterations=loop_iterations,
    )


def greedy_with_logprobs(engine: Any, prompts: Sequence[Sequence[int]], max_new_tokens: int) -> list[dict[str, Any]]:
    """Greedy tokens and the log-prob of tokens ``1..n-1``, aligned with ``parity.token_logprobs``."""
    ids = [list(p) for p in prompts]
    outputs = engine.generate(
        input_ids=ids,
        sampling_params={"max_new_tokens": max_new_tokens, "temperature": 0.0, "ignore_eos": True},
        return_logprob=True,
        logprob_start_len=0,
    )
    rows = []
    for prompt, output in zip(ids, outputs, strict=True):
        meta = output["meta_info"]
        # Entries are (logprob, token_id, text); the first prompt token has no log-prob.
        scored = list(meta["input_token_logprobs"])[1:] + list(meta["output_token_logprobs"])
        tokens = prompt + list(output["output_ids"])
        if [entry[1] for entry in scored] != tokens[1:]:
            raise RuntimeError("SGLang log-probs are not aligned with its tokens")
        rows.append({"token_ids": tokens, "prompt_tokens": len(prompt), "logprobs": [entry[0] for entry in scored]})
    return rows
