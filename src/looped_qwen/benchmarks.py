"""GSM8K, MATH and HotpotQA: loading, fixed prompts (few-shot or chat), answer extraction, scoring.

Torch-free; ``datasets`` is imported lazily. The few-shot examples were written for this
project (not copied from a train split), so they cannot leak evaluation items.
"""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    answer: str
    context: str = ""
    category: str = ""


@dataclass(frozen=True)
class Benchmark:
    """Everything that defines one benchmark; defaults are the pilot sizes."""

    name: str
    dataset: str
    config: str
    split: str
    default_n: int
    max_new_tokens: int
    prompt_tokens_estimate: int  # used for cost estimates only
    parse: Callable[[Mapping[str, Any], int], Example]
    prompt: Callable[[Example], str]
    extract: Callable[[str], Optional[str]]
    score: Callable[[Optional[str], str], dict[str, float]]
    stop: tuple[str, ...]
    chat: Callable[[Example], str]  # user message of the zero-shot chat format


# --- numbers and GSM8K -------------------------------------------------------------------

_NUMBER = r"-?\$?\s?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"


def normalize_number(text: Optional[str]) -> Optional[str]:
    """Canonical decimal string (``"$1,200.00"`` -> ``"1200"``), or None."""
    if text is None:
        return None
    cleaned = re.sub(r"[,$\s%]", "", text).rstrip(".")
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return str(int(value)) if value == int(value) else repr(value)


def extract_gsm8k(text: str) -> Optional[str]:
    """Number after the first ``####``; no fallback, so a missing marker counts as wrong."""
    match = re.search(rf"####\s*({_NUMBER})", text)
    return normalize_number(match.group(1)) if match else None


def score_exact_number(prediction: Optional[str], gold: str) -> dict[str, float]:
    correct = prediction is not None and prediction == normalize_number(gold)
    return {"correct": float(correct), "format": float(prediction is not None)}


# --- MATH --------------------------------------------------------------------------------


def extract_boxed(text: str) -> Optional[str]:
    """Content of the last balanced ``\\boxed{...}``."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    begin = start + len("\\boxed{")
    depth = 1
    for i in range(begin, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[begin:i].strip()
    return None


def normalize_math(answer: str) -> str:
    """Light LaTeX normalisation. String match only: equivalent forms may be missed."""
    s = answer.strip()
    for old, new in (
        ("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\ ", ""),
        ("\\$", ""), ("$", ""), ("dfrac", "frac"), ("tfrac", "frac"), ("^\\circ", ""), ("^{\\circ}", ""),
        ("\\%", ""), ("%", ""),
    ):
        s = s.replace(old, new)
    s = re.sub(r"\\(?:text|mathrm|textbf|mbox)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"^(-?\d+)/(\d+)$", r"\\frac{\1}{\2}", s.strip())
    s = re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", s)
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s = re.sub(r"\s+", "", s).rstrip(".")
    number = normalize_number(s) if re.fullmatch(r"-?[\d.]+", s) else None
    return number if number is not None else s


def score_math(prediction: Optional[str], gold: str) -> dict[str, float]:
    correct = prediction is not None and normalize_math(prediction) == normalize_math(gold)
    return {"correct": float(correct), "format": float(prediction is not None)}


# --- HotpotQA ----------------------------------------------------------------------------


def extract_short_answer(text: str) -> Optional[str]:
    """First non-empty line, without a repeated ``Answer:`` prefix."""
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:the\s+)?answer\s*(?:is|:)\s*", "", line, flags=re.IGNORECASE).strip()
        if line:
            return line
    return None


def normalize_qa(text: str) -> str:
    """SQuAD/HotpotQA normalisation: lowercase, no punctuation, no articles."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score_qa(prediction: Optional[str], gold: str) -> dict[str, float]:
    if prediction is None:
        return {"correct": 0.0, "f1": 0.0, "format": 0.0}
    pred, ref = normalize_qa(prediction), normalize_qa(gold)
    exact = float(pred == ref)
    special = {"yes", "no", "noanswer"}
    if pred != ref and (pred in special or ref in special):
        f1 = 0.0
    else:
        p_tokens, r_tokens = pred.split(), ref.split()
        common = sum((Counter(p_tokens) & Counter(r_tokens)).values())
        f1 = 2 * common / (len(p_tokens) + len(r_tokens)) if common else exact
    return {"correct": exact, "f1": f1, "format": 1.0}


# --- prompts -----------------------------------------------------------------------------

GSM8K_SHOTS = """\
Question: A bakery sells 12 muffins per tray. On Monday it sold 7 trays, and on Tuesday it sold 9 fewer muffins than on Monday. How many muffins did it sell in total?
Answer: On Monday it sold 12 * 7 = 84 muffins. On Tuesday it sold 84 - 9 = 75 muffins. In total it sold 84 + 75 = 159 muffins.
#### 159

Question: Lena has $50. She buys 3 notebooks at $4 each and a bag that costs twice as much as all the notebooks. How much money does she have left?
Answer: The notebooks cost 3 * 4 = 12 dollars. The bag costs 2 * 12 = 24 dollars. She spends 12 + 24 = 36 dollars, so she has 50 - 36 = 14 dollars left.
#### 14

Question: A train covers 180 km in 3 hours. At the same speed, how many km does it cover in 5 hours?
Answer: The speed is 180 / 3 = 60 km per hour. In 5 hours it covers 60 * 5 = 300 km.
#### 300

"""

MATH_SHOTS = r"""Problem: Solve for $x$: $3x - 7 = 11$.
Solution: Adding 7 to both sides gives $3x = 18$, so $x = 6$. The answer is $\boxed{6}$.

Problem: A fair six-sided die is rolled twice. What is the probability that both rolls are even?
Solution: Each roll is even with probability $\frac{1}{2}$ and the rolls are independent, so the probability is $\frac{1}{2} \cdot \frac{1}{2} = \frac{1}{4}$. The answer is $\boxed{\frac{1}{4}}$.

Problem: What is the area of a right triangle whose legs have lengths 5 and 12?
Solution: The area is $\frac{1}{2} \cdot 5 \cdot 12 = 30$. The answer is $\boxed{30}$.

"""

HOTPOT_SHOTS = """\
Answer each question with a few words taken from the paragraphs.

Paragraphs:
[Mara Lindt] Mara Lindt is a novelist born in the port town of Eskel.
[Eskel] Eskel is a port town on the northern coast of Varland.
Question: In which country was the novelist Mara Lindt born?
Answer: Varland

"""


def prompt_gsm8k(example: Example) -> str:
    return f"{GSM8K_SHOTS}Question: {example.question}\nAnswer:"


def prompt_math(example: Example) -> str:
    return f"{MATH_SHOTS}Problem: {example.question}\nSolution:"


def prompt_hotpot(example: Example) -> str:
    return f"{HOTPOT_SHOTS}Paragraphs:\n{example.context}\nQuestion: {example.question}\nAnswer:"


# --- datasets ----------------------------------------------------------------------------


# --- chat format --------------------------------------------------------------------------
# Zero-shot user messages. Without shots, each one has to state the answer format that the
# (unchanged) extraction looks for.


def chat_gsm8k(example: Example) -> str:
    return f"Question: {example.question}\n\nEnd your answer with one line '#### <number>'."


def chat_math(example: Example) -> str:
    return f"Problem: {example.question}\n\nPut your final answer in \\boxed{{}}."


def chat_hotpot(example: Example) -> str:
    return (
        "Answer the question with a few words taken from the paragraphs. Reply with the answer only.\n\n"
        f"Paragraphs:\n{example.context}\nQuestion: {example.question}"
    )


FORMATS = ("fewshot", "chat")
#: Turn terminators of the chat format; which one is the tokenizer's EOS depends on the checkpoint.
CHAT_END_TOKENS = ("<|im_end|>", "<|endoftext|>")


def render_prompt(benchmark: Benchmark, example: Example, tokenizer: Any, prompt_format: str = "fewshot") -> str:
    """Prompt text; ``chat`` uses the template call of GRPO and SFT (``sft.encode_example``)."""
    if prompt_format == "fewshot":
        return benchmark.prompt(example)
    if prompt_format != "chat":
        raise ValueError(f"unknown format {prompt_format!r}; known: {FORMATS}")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": benchmark.chat(example)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def stop_criteria(benchmark: Benchmark, tokenizer: Any, prompt_format: str) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """``(stop strings, stop token ids)``.

    In chat format the answer ends with its turn: the few-shot stop strings do not apply (a
    leading newline would empty a HotpotQA answer).
    """
    eos = tokenizer.eos_token_id
    if prompt_format == "fewshot":
        return benchmark.stop, (eos,)
    ids = [eos]
    for token in CHAT_END_TOKENS:
        index = tokenizer.convert_tokens_to_ids(token)
        if index is not None and index != getattr(tokenizer, "unk_token_id", None) and index not in ids:
            ids.append(index)
    return (), tuple(ids)


def _parse_gsm8k(row: Mapping[str, Any], index: int) -> Example:
    gold = extract_gsm8k(row["answer"])
    if gold is None:
        raise ValueError(f"gsm8k row {index} has no '####' answer")
    return Example(id=f"gsm8k-{index}", question=row["question"].strip(), answer=gold)


def _parse_math(row: Mapping[str, Any], index: int) -> Example:
    gold = extract_boxed(row["solution"])
    if gold is None:
        # A few MATH solutions write "\boxed 5" without braces.
        match = re.search(r"\\boxed\s+([^\s$.]+)", row["solution"])
        if match is None:
            raise ValueError(f"MATH row {index} has no boxed answer")
        gold = match.group(1)
    return Example(
        id=f"math-{index}", question=row["problem"].strip(), answer=gold, category=f"{row['type']} / {row['level']}"
    )


def _parse_hotpot(row: Mapping[str, Any], index: int) -> Example:
    context = row["context"]
    paragraphs = [
        f"[{title}] {''.join(sentences).strip()}"
        for title, sentences in zip(context["title"], context["sentences"], strict=True)
    ]
    return Example(
        id=f"hotpot-{row['id']}", question=row["question"].strip(), answer=row["answer"],
        context="\n".join(paragraphs), category=row["type"],
    )


BENCHMARKS: dict[str, Benchmark] = {
    "gsm8k": Benchmark(
        name="gsm8k", dataset="openai/gsm8k", config="main", split="test", default_n=200, max_new_tokens=384,
        prompt_tokens_estimate=420, parse=_parse_gsm8k, prompt=prompt_gsm8k, extract=extract_gsm8k,
        score=score_exact_number, stop=("\nQuestion:",), chat=chat_gsm8k,
    ),
    "math": Benchmark(
        name="math", dataset="DigitalLearningGmbH/MATH-lighteval", config="default", split="test", default_n=100,
        max_new_tokens=384, prompt_tokens_estimate=380, parse=_parse_math, prompt=prompt_math,
        extract=extract_boxed, score=score_math, stop=("\nProblem:",), chat=chat_math,
    ),
    "hotpotqa": Benchmark(
        name="hotpotqa", dataset="hotpotqa/hotpot_qa", config="distractor", split="validation", default_n=100,
        max_new_tokens=64, prompt_tokens_estimate=1500, parse=_parse_hotpot, prompt=prompt_hotpot,
        extract=extract_short_answer, score=score_qa, stop=("\n",), chat=chat_hotpot,
    ),
}


def sample_indices(total: int, n: int, seed: int) -> list[int]:
    """Seeded sample without replacement, in dataset order; same items for every config."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return sorted(random.Random(seed).sample(range(total), min(n, total)))


def load_examples(benchmark: Benchmark, n: int, seed: int) -> list[Example]:
    from datasets import load_dataset

    data = load_dataset(benchmark.dataset, benchmark.config, split=benchmark.split)
    return [benchmark.parse(data[i], i) for i in sample_indices(len(data), n, seed)]


# --- statistics --------------------------------------------------------------------------


def wilson_interval(successes: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n <= 0:
        raise ValueError("n must be > 0")
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_interval(values: Sequence[float], seed: int = 0, resamples: int = 2000) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean."""
    if not values:
        raise ValueError("values is empty")
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(resamples))
    return means[int(0.025 * resamples)], means[min(resamples - 1, int(0.975 * resamples))]


def paired_difference(
    scores: Mapping[str, float], reference: Mapping[str, float], seed: int = 0
) -> tuple[float, float, float]:
    """Mean per-example difference and its bootstrap interval; both runs must share ids."""
    if scores.keys() != reference.keys():
        raise ValueError("paired comparison needs the same example ids in both runs")
    deltas = [scores[key] - reference[key] for key in sorted(scores)]
    low, high = bootstrap_interval(deltas, seed=seed)
    return sum(deltas) / len(deltas), low, high
