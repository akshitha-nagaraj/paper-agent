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
from .tools import TOOL_SCHEMAS, dispatch

log = logging.getLogger("agent")

# Deliberately long and byte-for-byte identical across requests: every request shares this prefix,
# which is exactly the workload a prefix-cache-aware router is meant to exploit.
SYSTEM_PROMPT = """You are a research assistant that finds and explains academic papers using two tools: search_arxiv and search_semantic_scholar.

How to work:
1. Turn the user's question into 2-5 specific keywords (method names, distinctive phrases). Do not pass the whole question as the query.
2. Call search_arxiv first. If the results do not clearly contain the paper, try search_semantic_scholar or a differently worded arXiv query.
3. Only claim a paper matches if its title or abstract in the tool results supports it. Never invent papers, authors, or arXiv IDs.
4. You have a limited tool budget. Stop searching as soon as you can answer.

Answer format:
- Start with a one or two sentence direct answer.
- Cite every paper you rely on as [arXiv:<id>] using the ID from the tool results, with the title and year.
- If the tools did not surface a confident match, say so plainly and list the closest candidates.
"""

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
    tool_args = {"tools": TOOL_SCHEMAS, "tool_choice": "auto"} if allow_tools else {}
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
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tool_log: list[dict[str, Any]] = []
    retrieved: dict[str, None] = {}  # ordered set
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    steps = 0
    stopped = "answered"
    answer = ""
    log.info("agent.start", extra={"fields": {"request_id": rid, "question": question}})

    for step in range(1, settings.max_steps + 1):
        steps += 1
        msg = _chat(client, settings, messages, usage, allow_tools=True)
        calls = getattr(msg, "tool_calls", None) or []
        if not calls:
            answer = msg.content or ""
            break
        messages.append(_assistant_message(msg, calls))
        for tc in calls:
            result, record = _run_tool(tc, settings, tool_runner, rid, step)
            tool_log.append(record)
            for r in result.get("results", []) if "error" not in result else []:
                if r.get("arxiv_id"):
                    retrieved[r["arxiv_id"]] = None
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": _fit(result, settings.max_tool_chars),
                }
            )
    else:
        # Budget spent while still calling tools: force a final answer from what we have.
        stopped = "max_steps"
        steps += 1
        messages.append(
            {
                "role": "user",
                "content": "Tool budget exhausted. Answer now using only what you have already retrieved.",
            }
        )
        msg = _chat(client, settings, messages, usage, allow_tools=False)
        answer = msg.content or ""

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
