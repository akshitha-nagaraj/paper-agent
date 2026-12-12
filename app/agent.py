"""Tool-calling loop over any OpenAI-compatible chat endpoint (vLLM, the prefix router, Ollama...)."""
import json
import logging
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from openai import OpenAI

from .config import Settings
from .tools import dispatch, tool_schemas

log = logging.getLogger("agent")

# Identical across requests (for a given tool set): every request shares this prefix, which is
# exactly the workload a prefix-cache-aware router is meant to exploit.
_PROMPT_HEAD = """You are a research assistant that finds and explains academic papers using these tools: {tools}.

How to work:
1. Turn the user's question into 2-5 specific keywords (method names, distinctive phrases). Do not pass the whole question as the query.
2. Call search_arxiv first. If the results do not clearly contain the paper, try search_arxiv_titles (if you can guess words from the title) or a differently worded query.{s2_line}
3. Only claim a paper matches if its title or abstract in the tool results supports it. Never invent papers, authors, or arXiv IDs.
4. You have a limited tool budget. Stop searching as soon as you can answer.
"""
_PROMPT_TAIL = """
Answer format:
- Start with a one or two sentence direct answer.
- Cite every paper you rely on as [arXiv:<id>] using the ID from the tool results, with the title and year.
- If the tools did not surface a confident match, say so plainly and list the closest candidates.
"""


def build_system_prompt(settings: Settings) -> str:
    names = [t["function"]["name"] for t in tool_schemas(settings)]
    s2 = " search_semantic_scholar is another option when arXiv misses." if "search_semantic_scholar" in names else ""
    return _PROMPT_HEAD.format(tools=", ".join(names), s2_line=s2) + _PROMPT_TAIL


# The prompt with arXiv tools only (no Semantic Scholar key), kept for tests and the router use case.
SYSTEM_PROMPT = build_system_prompt(Settings())

VERIFY_PROMPT = """You check search results. Reply with exactly YES or NO."""
# Tested offline on dev answers whose correctness was known (48 answer/paper pairs, 9 correct):
# this wording accepted 7 of 9 correct papers and rejected 33 of 39 wrong ones. A stricter
# "matches every detail" wording accepted only 2 of 9 correct papers.
VERIFY_QUESTION = """Question: {question}

Candidate paper: {title}
Abstract (start, cut off): {summary}

The abstract is cut off, so it may not mention everything. Could this candidate be the paper the question is asking about? Reply NO only if it is clearly about a different problem or setting, or if it contradicts a specific detail in the question. Otherwise reply YES."""

# An answer that says no paper matches. The check's feedback asks for this wording.
_ABSTAINS = re.compile(r"no matching paper|none of the (?:papers|results)|not (?:directly )?found", re.I)

_CITED = re.compile(r"arxiv:\s*(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Za-z]{2})?/\d{7})", re.I)


def make_client(settings: Settings) -> OpenAI:
    return OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout,
        max_retries=1,
    )


@dataclass
class AgentResult:
    request_id: str
    answer: str
    cited_arxiv_ids: list[str]
    retrieved_arxiv_ids: list[str]
    steps: int
    tool_calls: list[dict[str, Any]]
    latency_s: float
    usage: dict[str, int]
    stopped_reason: str = "answered"  # or "max_steps"
    verify_accepts: int = 0  # answers whose cited paper the check accepted
    verify_rejects: int = 0  # answers the check did not accept
    fell_back_to_first_answer: bool = False  # the check rejected twice; the first answer was kept

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + " …[truncated]"


def _fit(result: dict[str, Any], n: int) -> str:
    """JSON for the model, at most n chars. Drops trailing (least relevant) results instead of cutting
    mid-object, so the model always sees valid JSON with complete records and real arXiv IDs."""
    results = list(result.get("results") or [])
    text = json.dumps(result)
    while len(text) > n and results:
        results.pop()
        text = json.dumps({**result, "results": results, "dropped_for_length": True})
    return _clip(text, n)


def _assistant_message(msg: Any, calls: list[Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
            }
            for tc in calls
        ],
    }


def _chat(client: Any, settings: Settings, messages: list[dict], usage: dict[str, int], allow_tools: bool):
    # The forced final answer sends no tools at all instead of tool_choice="none": Ollama ignores
    # tool_choice and kept returning a tool call with empty text (checked with qwen2.5:7b-instruct).
    tool_args = {"tools": tool_schemas(settings), "tool_choice": "auto"} if allow_tools else {}
    resp = client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=settings.temperature,
        **tool_args,
    )
    u = getattr(resp, "usage", None)
    if u is not None:
        usage["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
        usage["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0
    return resp.choices[0].message


def _run_tool(tc: Any, settings: Settings, tool_runner: Callable, rid: str, step: int):
    name = tc.function.name
    t0 = time.perf_counter()
    try:
        args = json.loads(tc.function.arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
    except ValueError:
        args = {}
        result: dict[str, Any] = {"error": "arguments were not valid JSON"}
    else:
        result = tool_runner(name, args, settings)
    result = dict(result)
    retries = result.pop("retries", 0)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    ok = "error" not in result
    record = {
        "step": step,
        "name": name,
        "args": args,
        "latency_ms": latency_ms,
        "ok": ok,
        "n_results": len(result.get("results", [])) if ok else 0,
        "retries": retries,
    }
    log.info("tool.call", extra={"fields": {"request_id": rid, **record}})
    return result, record


def _check_answer(question: str, answer: str, retrieved: dict[str, dict], client: Any,
                  settings: Settings, usage: dict[str, int]) -> str | None:
    """None to accept the answer, or feedback telling the model why it must keep looking.

    Checks the first paper the answer cites, using the title and abstract snippet the search
    already returned (no new request): a cited ID that no search returned is sent back, and so
    is a paper that a separate yes/no question to the model says does not match. An answer that
    cites nothing (for example "no matching paper was found") is accepted as is."""
    cited = [m.group(1) for m in _CITED.finditer(answer)]
    if not cited:
        return None
    first = cited[0]
    paper = retrieved.get(first)
    if paper is None:
        return (f"You cited [arXiv:{first}], but none of your searches returned it. Only cite IDs from "
                "the search results. Search again, or say that no matching paper was found.")
    check = [
        {"role": "system", "content": VERIFY_PROMPT},
        {"role": "user", "content": (
            VERIFY_QUESTION.format(question=question, title=paper.get("title", ""),
                                   summary=paper.get("summary", "")))},
    ]
    verdict = (_chat(client, settings, check, usage, allow_tools=False).content or "").strip().upper()
    if verdict.startswith("YES"):
        return None
    return (f"Check failed: [arXiv:{first}] \"{paper.get('title', '')}\" does not look like the paper the "
            "question describes. Search again with different keywords, or use search_arxiv_titles if you "
            "can guess words from the title. If nothing matches, say that no matching paper was found.")


def run_agent(
    question: str,
    *,
    client: Any,
    settings: Settings,
    tool_runner: Callable[[str, dict, Settings], dict] = dispatch,
    request_id: str | None = None,
) -> AgentResult:
    rid = request_id or uuid.uuid4().hex[:12]
    t_start = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(settings)},
        {"role": "user", "content": question},
    ]
    tool_log: list[dict[str, Any]] = []
    retrieved: dict[str, dict] = {}  # arXiv ID -> the result record, in the order first seen
    searched: set[tuple[str, str]] = set()
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    steps = 0
    stopped = "answered"
    answer = ""
    accepts = rejects = 0
    first_answer: str | None = None  # the answer the check sent back, kept as a fallback
    fell_back = False
    log.info("agent.start", extra={"fields": {"request_id": rid, "question": question}})

    while True:
        if steps >= settings.max_steps:
            # Budget spent: force a final answer from what was retrieved, with no tools offered.
            stopped = "max_steps"
            steps += 1
            messages.append({"role": "user", "content": (
                "Tool budget exhausted. Answer now using only what you have already retrieved. "
                "If none of those papers matches every detail of the question, say that no matching "
                "paper was found and list the closest candidates.")})
            answer = _chat(client, settings, messages, usage, allow_tools=False).content or ""
            if settings.verify and first_answer is not None and not _ABSTAINS.search(answer):
                if _check_answer(question, answer, retrieved, client, settings, usage) is not None:
                    rejects += 1
                    answer, fell_back = first_answer, True
            break
        steps += 1
        msg = _chat(client, settings, messages, usage, allow_tools=True)
        calls = getattr(msg, "tool_calls", None) or []
        if not calls:
            answer = msg.content or ""
            if not settings.verify:
                break
            feedback = _check_answer(question, answer, retrieved, client, settings, usage)
            if feedback is None:
                accepts += bool(_CITED.search(answer))
                break
            if first_answer is not None:
                # Second rejection. Keep this answer only if it says nothing matches; otherwise the
                # first answer, so a wrong rejection never costs a correct first answer.
                rejects += 1
                if not _ABSTAINS.search(answer):
                    answer, fell_back = first_answer, True
                break
            first_answer = answer
            rejects += 1
            log.info("agent.verify_reject", extra={"fields": {"request_id": rid, "feedback": feedback}})
            messages.append({"role": "assistant", "content": answer})
            messages.append({"role": "user", "content": feedback})
            continue
        messages.append(_assistant_message(msg, calls))
        for tc in calls:
            key = (tc.function.name, " ".join(str(tc.function.arguments).lower().split()))
            if key in searched:
                # The same search again returns the same results; say so instead of repeating them.
                result = {"error": "You already ran this exact search. Use different keywords or the other tool."}
                record = {"step": steps, "name": tc.function.name, "args": tc.function.arguments,
                          "latency_ms": 0.0, "ok": False, "n_results": 0, "retries": 0, "duplicate": True}
            else:
                searched.add(key)
                result, record = _run_tool(tc, settings, tool_runner, rid, steps)
            tool_log.append(record)
            for r in result.get("results", []) if "error" not in result else []:
                if r.get("arxiv_id"):
                    retrieved.setdefault(r["arxiv_id"], r)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": _fit(result, settings.max_tool_chars),
                }
            )

    cited = list(dict.fromkeys(m.group(1) for m in _CITED.finditer(answer)))
    result_obj = AgentResult(
        request_id=rid,
        answer=answer,
        cited_arxiv_ids=cited,
        retrieved_arxiv_ids=list(retrieved),
        steps=steps,
        tool_calls=tool_log,
        latency_s=round(time.perf_counter() - t_start, 3),
        usage=usage,
        stopped_reason=stopped,
        verify_accepts=accepts,
        verify_rejects=rejects,
        fell_back_to_first_answer=fell_back,
    )
    log.info(
        "agent.done",
        extra={
            "fields": {
                "request_id": rid,
                "steps": steps,
                "tool_calls": len(tool_log),
                "latency_s": result_obj.latency_s,
                "stopped_reason": stopped,
                **usage,
            }
        },
    )
    return result_obj


# Baseline for the eval: the same model with no tools, answering from what it learned in training.
# The gap between this and run_agent is what the tools add.
CLOSED_BOOK_PROMPT = """You are a research assistant. Answer from your own knowledge; you have no tools.
Start with a one or two sentence direct answer. Cite every paper you rely on as [arXiv:<id>] with the title and year.
If you are not confident which paper it is, say so plainly instead of guessing an ID.
"""


def run_closed_book(question: str, *, client: Any, settings: Settings, **_: Any) -> AgentResult:
    rid = uuid.uuid4().hex[:12]
    t_start = time.perf_counter()
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    messages = [{"role": "system", "content": CLOSED_BOOK_PROMPT}, {"role": "user", "content": question}]
    answer = _chat(client, settings, messages, usage, allow_tools=False).content or ""
    return AgentResult(
        request_id=rid,
        answer=answer,
        cited_arxiv_ids=list(dict.fromkeys(m.group(1) for m in _CITED.finditer(answer))),
        retrieved_arxiv_ids=[],
        steps=1,
        tool_calls=[],
        latency_s=round(time.perf_counter() - t_start, 3),
        usage=usage,
    )
