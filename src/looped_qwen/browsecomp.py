"""Agentic BrowseComp-Plus baseline: the model searches a BM25 index, then answers.

Torch-free. ``tantivy``, ``pyarrow``, ``datasets``, ``huggingface_hub`` and ``matplotlib`` are
imported only by the functions that need them, so parsing, scoring and the loop are testable
without network or GPU. See ``docs/browsecomp-agentique.md``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from .benchmarks import (
    CHAT_END_TOKENS, bootstrap_interval, normalize_qa, sample_indices, score_qa, wilson_interval,
)

QUESTIONS_REPO = "Tevatron/browsecomp-plus"
CORPUS_REPO = "Tevatron/browsecomp-plus-corpus"

#: The closing tag is cut with the stop string; the parser does not need it.
STOP_STRINGS = ("</tool_call>",)
FORCED_STOP_STRINGS = ("<tool_call>",)
FORCED_MAX_NEW_TOKENS = 48
#: Prefilled after the generation prompt to force an answer.
FORCED_PREFIX = "Final answer:"

# Dense reward (see dense_reward).
REWARD_F1_WEIGHT = 0.5
REWARD_DOCS_WEIGHT = 0.2
REWARD_FORMAT_WEIGHT = 0.1
REWARD_SEARCH_PENALTY = 0.05
REWARD_FREE_SEARCHES = 2

#: Split of the 830 questions (see split_rows).
SPLITS = ("sample", "train", "eval")
TRAIN_QUESTIONS = 600
SPLIT_SEED = 0

#: A query word of at least this length also matches words sharing this many first letters.
STEM_PREFIX = 4
_QUERY_STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have he her his how in is it its of on or she that the "
    "their them they this to was were what when where which who whom why with".split()
)

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the document collection and return a passage of each of the best matching documents.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Search keywords."}},
            "required": ["query"],
        },
    },
}

SYSTEM_PROMPT = (
    "Answer the user's question by searching a document collection with the search tool. You can search at most "
    "{max_searches} times. Use short keyword queries and base your answer on the results. When you know the answer, "
    "stop calling tools and reply with one short line starting with 'Final answer:'."
)


# --- parsing and scoring ------------------------------------------------------------------


@dataclass(frozen=True)
class Action:
    kind: str  # "search", "answer", "invalid" (unusable tool call) or "none" (empty reply)
    content: str = ""  # query or answer
    before: str = ""  # text generated before a tool call
    marked: bool = False  # the answer followed "Final answer:"


def clean_text(text: str) -> str:
    """Reply without thinking blocks, chat tokens and stray tool markup."""
    text = re.sub(r"<think>.*?(?:</think>|\Z)", " ", text, flags=re.DOTALL)
    text = re.sub(r"<\|[^|<>]*\|>|</think>|</?tool_call>|</?function[^>]*>|</?parameter[^>]*>", " ", text)
    return text.strip()


def _query_of(body: str) -> Optional[str]:
    """Query of one ``<tool_call>`` body, or ``None``.

    Native Qwen3.5 form: ``<function=search><parameter=query>...</parameter></function>``.
    Fallback: Hermes JSON, ``{"name": "search", "arguments": {"query": "..."}}``.
    """
    query: Any = None
    if body.lstrip().startswith("{"):
        try:
            call = json.JSONDecoder().raw_decode(body.lstrip())[0]
            arguments = call.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if call.get("name") == "search":
                query = arguments.get("query")
        except (ValueError, AttributeError):
            return None
    else:
        match = re.search(
            r"<function=search>.*?<parameter=query>(.*?)(?:</parameter>|</function>|\Z)", body, flags=re.DOTALL
        )
        query = match.group(1) if match else None
    return (" ".join(query.split()) or None) if isinstance(query, str) else None


def parse_action(text: str) -> Action:
    """The first tool call if there is one, else the reply is the final answer."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    call = re.search(r"<tool_call>", text)
    if call is not None:
        before = clean_text(text[: call.start()])
        query = _query_of(text[call.end():].split("</tool_call>")[0])
        return Action("search", query, before) if query else Action("invalid", before=before)
    cleaned = clean_text(text)
    markers = list(re.finditer(r"final answer\s*\**\s*:", cleaned, flags=re.IGNORECASE))
    if markers:
        cleaned = cleaned[markers[-1].end():].strip(" *\n").split("\n")[0].strip(" *")
    return Action("answer", cleaned, marked=bool(markers)) if cleaned else Action("none")


def contains_answer(texts: Sequence[str], gold: str) -> float:
    """Whole-word presence of the normalised answer in any of the texts."""
    needle = normalize_qa(gold)
    if not needle:
        return 0.0
    return float(any(f" {needle} " in f" {normalize_qa(t)} " for t in texts))


# --- prompt -------------------------------------------------------------------------------


def initial_messages(question: str, max_searches: int) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_searches=max_searches)},
        {"role": "user", "content": question.strip()},
    ]


def render_chat(tokenizer: Any, messages: Sequence[Mapping[str, Any]]) -> str:
    """Prompt of the next assistant turn with the model's own tool-calling template."""
    options = {"tools": [SEARCH_TOOL], "tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(list(messages), enable_thinking=False, **options)
    except TypeError:  # a tokenizer that does not accept the switch
        return tokenizer.apply_chat_template(list(messages), **options)


def end_token_ids(tokenizer: Any) -> tuple[int, ...]:
    """EOS and the turn terminators: the EOS of a base checkpoint may not be ``<|im_end|>``."""
    ids = [tokenizer.eos_token_id]
    for token in CHAT_END_TOKENS:
        index = tokenizer.convert_tokens_to_ids(token)
        if index is not None and index != getattr(tokenizer, "unk_token_id", None) and index not in ids:
            ids.append(index)
    return tuple(ids)


def make_snippet(text: str, chars: int, query: str = "") -> str:
    """``chars`` characters of the document on one line, around the best group of query words.

    "Best" is the window with the most distinct query words, then the most occurrences, then the
    earliest; without any match, the head of the document. Chat and tool markup is removed so a
    document cannot forge it.
    """
    clean = re.sub(
        r"<\|[^|<>]*\|>|</?(?:tool_call|tool_response|tools|think)>|</?(?:function|parameter)(?:=[^>]*)?>",
        " ", text,
    )
    clean = " ".join(clean.split())
    words = set(re.findall(r"\w+", query.lower()))
    words = (words - _QUERY_STOPWORDS) or words
    start = _window_start(clean, chars, words) if words and len(clean) > chars else 0
    return clean[start:start + chars].strip()


def _window_start(text: str, chars: int, terms: set[str]) -> int:
    prefixes: dict[str, str] = {}
    for term in sorted(terms):
        if len(term) >= STEM_PREFIX:
            prefixes.setdefault(term[:STEM_PREFIX], term)
    matches = []  # (start, end, query term)
    for found in re.finditer(r"\w+", text):
        word = found.group().lower()
        term = word if word in terms else prefixes.get(word[:STEM_PREFIX]) if len(word) >= STEM_PREFIX else None
        if term:
            matches.append((found.start(), found.end(), term))

    best, span, counts, right = (0, 0), None, {}, 0
    for left, (first, _, term) in enumerate(matches):
        while right < len(matches) and matches[right][1] - first <= chars:
            counts[matches[right][2]] = counts.get(matches[right][2], 0) + 1
            right += 1
        if right <= left:  # a single word longer than the window
            right = left + 1
            continue
        score = (len(counts), right - left)
        if score > best:
            best, span = score, (first, matches[right - 1][1])
        counts[term] -= 1
        if not counts[term]:
            del counts[term]
    if span is None:
        return 0

    first, last = span
    start = max(0, min(first - (chars - (last - first)) // 2, len(text) - chars))
    if start and text[start - 1] != " ":  # do not begin inside a word
        start = text.find(" ", start, first) + 1 or first
    return start


def format_results(snippets: Sequence[str]) -> str:
    """Content of the ``tool`` message; the template wraps it in ``<tool_response>``."""
    return "\n".join(f"[{i}] {s}" for i, s in enumerate(snippets, 1)) or "No result."


# --- agent loop ---------------------------------------------------------------------------


@dataclass
class Trajectory:
    id: str
    question: str
    gold: str
    messages: list[dict[str, Any]] = field(default_factory=list)  # grows turn by turn
    prompt: str = ""  # rendered prompt of the next turn
    outputs: list[str] = field(default_factory=list)  # raw text of each turn
    searches:list[dict[str, Any]] = field(default_factory=list)
    snippets: list[str] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)  # full texts retrieved, for scoring only
    answer: Optional[str] = None
    formatted: bool = False  # unforced "Final answer:" in a closed turn
    forced: Optional[str] = None  # why the answer was forced
    new_tokens: int = 0
    prompt_tokens: int = 0  # of the last turn
    turns: int = 0
    finish_reason: str = ""
    done: bool = False

    def force(self, reason: str, render: "Render") -> None:
        self.prompt = render(self.messages) + FORCED_PREFIX
        self.forced = reason


@dataclass(frozen=True)
class TurnOutput:
    text: str
    new_tokens: int
    prompt_tokens: int
    finish_reason: str


#: ``generate(prompts, stop_strings, max_new_tokens)``, one output per prompt.
Generate = Callable[[Sequence[str], tuple[str, ...], int], Sequence[TurnOutput]]
#: ``search(query, k)`` returns ``(docid, text)`` pairs.
Search = Callable[[str, int], Sequence[tuple[str, str]]]
#: ``render(messages)``, the prompt of the next assistant turn (see :func:`render_chat`).
Render = Callable[[Sequence[Mapping[str, Any]]], str]


def run_agent(
    examples: Sequence[Mapping[str, str]],
    generate: Generate,
    search: Search,
    render: Render,
    count_tokens: Callable[[str], int],
    *,
    max_searches: int = 4,
    top_k: int = 3,
    snippet_chars: int = 700,
    max_new_tokens: int = 256,
    context_length: int = 8192,
    deadline: Optional[float] = None,
    on_done: Callable[[Trajectory], None] = lambda t: None,
    on_turn: Callable[[Mapping[str, Any]], None] = lambda m: None,
) -> list[Trajectory]:
    """All active trajectories advance together, one generation batch per kind of turn.

    Returns every trajectory; those cut by ``deadline`` have ``done=False``.
    """
    room = context_length - 8  # margin for special tokens
    trajectories = []
    for example in examples:
        messages = initial_messages(example["question"], max_searches)
        prompt = render(messages)
        if count_tokens(prompt) + max_new_tokens > room:
            raise ValueError(f"question {example['id']} does not fit in a context of {context_length} tokens")
        trajectories.append(Trajectory(example["id"], example["question"], example["answer"], messages, prompt))

    turn = 0
    while True:
        active = [t for t in trajectories if not t.done]
        if not active or (deadline is not None and time.monotonic() > deadline):
            return trajectories
        search_seconds = generate_seconds = 0.0
        # Forced trajectories have their own stop strings, hence their own batch.
        for forced in (False, True):
            group = [t for t in active if (t.forced is not None) == forced and not t.done]
            if not group:
                continue
            started = time.monotonic()
            outputs = generate(
                [t.prompt for t in group], FORCED_STOP_STRINGS if forced else STOP_STRINGS,
                FORCED_MAX_NEW_TOKENS if forced else max_new_tokens,
            )
            generate_seconds += time.monotonic() - started
            for t, out in zip(group, outputs, strict=True):
                t.turns += 1
                t.new_tokens += out.new_tokens
                t.prompt_tokens = out.prompt_tokens
                t.finish_reason = out.finish_reason
                t.outputs.append(out.text)
                if forced:
                    reply = clean_text(out.text.split("<tool_call>")[0]).split("\n")[0].strip(" *")
                    t.answer = reply or None
                    t.messages.append({"role": "assistant", "content": f"{FORCED_PREFIX} {reply}".strip()})
                    t.done = True
                    on_done(t)
                    continue
                action = parse_action(out.text)
                if action.kind == "answer":
                    t.answer = action.content
                    t.formatted = action.marked and out.finish_reason == "stop"
                    t.messages.append({"role": "assistant", "content": clean_text(out.text)})
                    t.done = True
                    on_done(t)
                elif action.kind == "none":
                    t.force("empty reply", render)
                elif action.kind == "invalid":
                    t.force("invalid tool call", render)
                else:
                    started = time.monotonic()
                    hits = search(action.content, top_k)
                    search_seconds += time.monotonic() - started
                    snippets = [make_snippet(text, snippet_chars, action.content) for _, text in hits]
                    t.searches.append({"query": action.content, "docids": [docid for docid, _ in hits]})
                    t.snippets += snippets
                    t.documents += [text for _, text in hits]
                    call = {"name": "search", "arguments": {"query": action.content}}
                    grown = [
                        *t.messages,
                        {"role": "assistant", "content": action.before,
                         "tool_calls": [{"type": "function", "function": call}]},
                        {"role": "tool", "content": format_results(snippets)},
                    ]
                    prompt = render(grown)
                    if count_tokens(prompt) + max_new_tokens > room:
                        t.force("context full", render)  # without the results that do not fit
                    else:
                        t.messages, t.prompt = grown, prompt
                        if len(t.searches) >= max_searches:
                            t.force("max searches", render)
            # A trajectory that just became forced runs in the second group of this same turn.
            if not forced:
                active = [t for t in active if not t.done]
        turn += 1
        on_turn({"kind": "turn", "turn": turn, "active": len(active), "generate_seconds": generate_seconds,
                 "search_seconds": search_seconds, "done": sum(t.done for t in trajectories)})


def dense_reward(em: float, f1: float, answer_in_docs: float, format: float, n_searches: int) -> float:
    """Exact match plus partial credit, minus a penalty for each search beyond the free ones."""
    return (
        em + REWARD_F1_WEIGHT * f1 + REWARD_DOCS_WEIGHT * answer_in_docs + REWARD_FORMAT_WEIGHT * format
        - REWARD_SEARCH_PENALTY * max(0, n_searches - REWARD_FREE_SEARCHES)
    )


def score_trajectory(t: Trajectory) -> dict[str, Any]:
    scores = score_qa(t.answer, t.gold)
    in_docs = contains_answer(t.documents, t.gold)
    return {
        "correct": scores["correct"], "f1": scores["f1"], "format": float(t.formatted),
        "answer_in_snippets": contains_answer(t.snippets, t.gold),
        "answer_in_docs": in_docs,
        "reward": dense_reward(scores["correct"], scores["f1"], in_docs, float(t.formatted), len(t.searches)),
    }


def row_of(t: Trajectory) -> dict[str, Any]:
    """Record of ``generations.jsonl``: the whole trajectory."""
    return {
        "id": t.id, "question": t.question, "gold": t.gold, "prediction": t.answer, "text": "\n".join(t.outputs),
        "messages": t.messages,
        "searches": t.searches, "scores": score_trajectory(t), "n_searches": len(t.searches), "forced": t.forced,
        "new_tokens": t.new_tokens, "prompt_tokens": t.prompt_tokens, "turns": t.turns,
        "finish_reason": t.finish_reason,
    }


def summarize(rows: Sequence[Mapping[str, Any]], expected: int) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"kind": "summary", "n": 0, "complete": False}
    summary: dict[str, Any] = {"kind": "summary", "n": n, "complete": n == expected}
    for key in ("correct", "format", "answer_in_snippets", "answer_in_docs"):
        total = sum(r["scores"][key] for r in rows)
        summary[key] = total / n
        summary[f"{key}_low"], summary[f"{key}_high"] = wilson_interval(total, n)
    f1 = [r["scores"]["f1"] for r in rows]
    summary["f1"] = sum(f1) / n
    summary["f1_low"], summary["f1_high"] = bootstrap_interval(f1)
    rewards = [r["scores"]["reward"] for r in rows]
    summary["reward"] = sum(rewards) / n
    summary["reward_low"], summary["reward_high"] = bootstrap_interval(rewards)
    for key in ("n_searches", "new_tokens", "prompt_tokens"):
        summary[f"mean_{key}"] = sum(r[key] for r in rows) / n
    summary["forced_rate"] = sum(r["forced"] is not None for r in rows) / n
    return summary


def plot_summary(summary: Mapping[str, Any], path: Any, title: str = "BrowseComp-Plus, BM25 agent") -> None:
    from matplotlib.figure import Figure

    names = {"correct": "exact match", "f1": "token F1", "format": "own 'Final answer:'",
             "answer_in_snippets": "answer in snippets", "answer_in_docs": "answer in retrieved docs"}
    fig = Figure(figsize=(7, 3.4), layout="constrained")
    ax = fig.subplots()
    for y, key in enumerate(names):
        value, low, high = summary[key], summary[f"{key}_low"], summary[f"{key}_high"]
        ax.barh(y, value, height=0.55, color="#257de0")
        ax.errorbar(value, y, xerr=[[max(0.0, value - low)], [max(0.0, high - value)]], color="#191919", capsize=3)
        ax.annotate(f"{value:.2f}", (max(value, high), y), xytext=(5, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(names)), list(names.values()))
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    partial = "" if summary["complete"] else ", partial"
    ax.set_title(f"{title} (n={summary['n']}{partial}, 95% intervals)", fontsize=10)
    fig.savefig(path, dpi=150, facecolor="white")


# --- questions ----------------------------------------------------------------------------


def looks_readable(query: str) -> bool:
    """A BrowseComp question is a sentence; an obfuscated one is a single base64 block."""
    return len(query.split()) >= 5


def decrypt_string(ciphertext: str, canary: str) -> str:
    """BrowseComp obfuscation: base64 of the text XORed with SHA256(canary), repeated.

    Written from the published scheme, not checked against the official ``decrypt_dataset.py``.
    """
    data = base64.b64decode(ciphertext, validate=True)
    key = hashlib.sha256(canary.encode()).digest()
    return bytes(b ^ key[i % len(key)] for i, b in enumerate(data)).decode("utf-8")


class UnreadableQuestions(RuntimeError):
    pass


def readable_examples(rows: Sequence[Mapping[str, Any]], canary: str = "") -> list[dict[str, str]]:
    """``id``, ``question`` and ``answer``, decrypted if needed; fails rather than evaluating noise.

    The canary is the row's own ``canary`` field if the dataset has one, else ``canary``.
    """
    examples = []
    for row in rows:
        query, answer = str(row["query"]), str(row["answer"])
        if not looks_readable(query):
            key = row.get("canary") or canary
            if not key:
                raise UnreadableQuestions(
                    f"query {row['query_id']} is not readable text: the dataset is obfuscated. Pass --canary with "
                    "the password used by scripts_build_index/decrypt_dataset.py (texttron/BrowseComp-Plus)"
                )
            try:
                query, answer = decrypt_string(query, key), decrypt_string(answer, key)
            except (binascii.Error, ValueError) as exc:  # UnicodeDecodeError is a ValueError
                raise UnreadableQuestions(
                    f"query {row['query_id']}: decryption failed ({type(exc).__name__}); wrong canary or another "
                    "scheme than the one of docs/browsecomp-agentique.md"
                ) from None
            if not looks_readable(query):
                raise UnreadableQuestions(f"query {row['query_id']} is still unreadable after decryption")
        examples.append({"id": str(row["query_id"]), "question": query, "answer": answer})
    return examples


def sample_rows(rows: Sequence[Mapping[str, Any]], n: int, seed: int) -> list[Mapping[str, Any]]:
    """Seeded sample that does not depend on the order of the files."""
    ordered = sorted(rows, key=lambda r: (len(str(r["query_id"])), str(r["query_id"])))
    return [ordered[i] for i in sample_indices(len(ordered), n, seed)]


def split_rows(
    rows: Sequence[Mapping[str, Any]], train_n: int = TRAIN_QUESTIONS, seed: int = SPLIT_SEED
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Seeded, disjoint ``(train, eval)`` that do not depend on the order of the files."""
    if not 0 < train_n < len(rows):
        raise ValueError(f"train_n must be in (0, {len(rows)}), got {train_n}")
    ordered = sorted(rows, key=lambda r: (len(str(r["query_id"])), str(r["query_id"])))
    chosen = set(sample_indices(len(ordered), train_n, seed))
    return ([r for i, r in enumerate(ordered) if i in chosen], [r for i, r in enumerate(ordered) if i not in chosen])


def select_rows(rows: Sequence[Mapping[str, Any]], split: str, n: int, seed: int) -> list[Mapping[str, Any]]:
    """``n`` questions (at most) of all of them (``sample``) or of one side of :func:`split_rows`.

    ``seed`` samples within the split; the split itself is fixed.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split != "sample":
        rows = split_rows(rows)[SPLITS.index(split) - 1]
    return sample_rows(rows, n, seed)


def load_question_rows() -> list[dict[str, Any]]:
    """``query_id``, ``query``, ``answer`` (and ``canary``) without the documents stored inline.

    Parquet files are read by column with range requests. Other formats are streamed, which
    transfers the whole files but keeps only these columns.
    """
    from huggingface_hub import HfFileSystem

    wanted = ("query_id", "query", "answer", "canary")
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{QUESTIONS_REPO}/**/*.parquet"))
    if files:
        import pyarrow.parquet as pq

        rows: list[dict[str, Any]] = []
        for path in files:
            with fs.open(path, "rb") as handle:
                parquet = pq.ParquetFile(handle)
                columns = [c for c in wanted if c in parquet.schema_arrow.names]
                rows += parquet.read(columns=columns).to_pylist()
        return rows
    from datasets import load_dataset

    stream = load_dataset(QUESTIONS_REPO, split="test", streaming=True)
    return [{k: row[k] for k in wanted if k in row} for row in stream]


# --- corpus and BM25 ----------------------------------------------------------------------


def download_corpus() -> list[str]:
    """Parquet files of the corpus, in the Hub cache (``HF_HOME``)."""
    from pathlib import Path

    from huggingface_hub import snapshot_download

    root = snapshot_download(CORPUS_REPO, repo_type="dataset", allow_patterns=["*.parquet"])
    files = sorted(str(p) for p in Path(root).rglob("*.parquet"))
    if not files:
        raise RuntimeError(f"no parquet file in {CORPUS_REPO}")
    return files


def corpus_documents(files: Sequence[str]):
    import pyarrow.parquet as pq

    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1000, columns=["docid", "text"]):
            for docid, text in zip(batch.column("docid").to_pylist(), batch.column("text").to_pylist()):
                yield str(docid), text or ""


def plain_query(query: str) -> str:
    """Words only, lowercased: quotes, colons or ``AND`` would be read as query syntax."""
    return " ".join(re.findall(r"\w+", query.lower())[:64])


class BM25Index:
    """Tantivy index of ``(docid, text)`` with English stemming, searched with BM25."""

    def __init__(self, documents, path: Optional[str] = None, heap_bytes: int = 1_000_000_000) -> None:
        import tantivy

        builder = tantivy.SchemaBuilder()
        builder.add_text_field("docid", stored=True, tokenizer_name="raw")
        builder.add_text_field("text", stored=True, tokenizer_name="en_stem")
        self.index = tantivy.Index(builder.build(), path=path)
        writer = self.index.writer(heap_bytes, 4)
        self.size = 0
        for docid, text in documents:
            writer.add_document(tantivy.Document(docid=docid, text=text))
            self.size += 1
        writer.commit()
        writer.wait_merging_threads()
        self.index.reload()
        self.searcher = self.index.searcher()

    @classmethod
    def open(cls, path: str) -> "BM25Index":
        """An index built earlier in ``path``."""
        import tantivy

        self = cls.__new__(cls)
        self.index = tantivy.Index.open(path)
        self.index.reload()
        self.searcher = self.index.searcher()
        self.size = self.searcher.num_docs
        return self

    def search(self, query: str, k: int) -> list[tuple[str, str]]:
        words = plain_query(query)
        if not words:
            return []
        hits = self.searcher.search(self.index.parse_query(words, ["text"]), k).hits
        docs = [self.searcher.doc(address) for _, address in hits]
        return [(doc["docid"][0], doc["text"][0]) for doc in docs]
