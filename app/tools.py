"""Paper-search tools: arXiv and Semantic Scholar, plus the OpenAI tool schemas."""
import re
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from .config import Settings

ARXIV_URL = "https://export.arxiv.org/api/query"
S2_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
ATOM = {"a": "http://www.w3.org/2005/Atom"}
_VERSION = re.compile(r"v\d+$")
_SUMMARY_CHARS = 400
# arXiv's API terms: no more than one request every 3 seconds. Shared by every thread, so
# `run_eval --concurrency N` queues arXiv calls instead of breaking the limit.
ARXIV_MIN_INTERVAL_S = 3.0
_arxiv_lock = threading.Lock()
_arxiv_last = 0.0


def _wait_for_arxiv() -> None:
    global _arxiv_last
    with _arxiv_lock:
        wait = _arxiv_last + ARXIV_MIN_INTERVAL_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _arxiv_last = time.monotonic()


# Semantic Scholar: an API key gets its own 1 request per second. Without one, requests share a
# pool with every other unauthenticated client and are often refused (HTTP 429), so go slower.
S2_MIN_INTERVAL_S = 1.1
S2_MIN_INTERVAL_NO_KEY_S = 3.0
_s2_lock = threading.Lock()
_s2_last = 0.0


def _wait_for_s2(has_key: bool) -> None:
    global _s2_last
    interval = S2_MIN_INTERVAL_S if has_key else S2_MIN_INTERVAL_NO_KEY_S
    with _s2_lock:
        wait = _s2_last + interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _s2_last = time.monotonic()


# Retries for rate limits (429), server errors (5xx) and timeouts. Other failures are returned at once.
MAX_ATTEMPTS = 4
BACKOFF_BASE_S = 2.0  # waits 2, 4, 8 seconds, unless the server sends Retry-After
_retry_sleep = time.sleep  # replaced in tests


class _Retries:
    """Counts retries for the tool call in progress (one per thread)."""

    local = threading.local()

    @classmethod
    def reset(cls) -> None:
        cls.local.n = 0

    @classmethod
    def add(cls) -> None:
        cls.local.n = getattr(cls.local, "n", 0) + 1

    @classmethod
    def count(cls) -> int:
        return getattr(cls.local, "n", 0)


def _get(url: str, wait: Any, **kwargs: Any) -> httpx.Response:
    """GET with spacing before every attempt and retries on 429, 5xx and timeouts.
    Raises the last error if every attempt fails; dispatch turns that into {"error": ...}."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        wait()
        try:
            resp = httpx.get(url, **kwargs)
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt == MAX_ATTEMPTS:
                raise
            delay = BACKOFF_BASE_S * 2 ** (attempt - 1)
        else:
            if resp.status_code != 429 and resp.status_code < 500:
                resp.raise_for_status()
                return resp
            if attempt == MAX_ATTEMPTS:
                resp.raise_for_status()
            try:
                delay = float(resp.headers.get("retry-after", ""))
            except ValueError:
                delay = BACKOFF_BASE_S * 2 ** (attempt - 1)
        _Retries.add()
        _retry_sleep(delay)
    raise AssertionError("unreachable")


def normalize_arxiv_id(raw: str) -> str:
    """'http://arxiv.org/abs/2309.06180v2' -> '2309.06180'."""
    raw = raw.strip()
    raw = re.sub(r"^https?://arxiv\.org/abs/", "", raw)
    raw = re.sub(r"^arxiv:", "", raw, flags=re.I)
    return _VERSION.sub("", raw)


def _clip(text: str | None, n: int = _SUMMARY_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _arxiv_query(query: str, joiner: str) -> str:
    terms = [t for t in re.split(r"\s+", query.strip()) if t][:8]
    return f" {joiner} ".join(f"all:{t}" for t in terms)


def _arxiv_request(query: str, joiner: str, max_results: int, timeout: float) -> list[dict]:
    return _arxiv_request_raw(_arxiv_query(query, joiner), max_results, timeout)


def _arxiv_request_raw(search_query: str, max_results: int, timeout: float) -> list[dict]:
    resp = _get(
        ARXIV_URL,
        _wait_for_arxiv,
        params={
            "search_query": search_query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
        },
        timeout=timeout,
        follow_redirects=True,
    )
    root = ET.fromstring(resp.text)
    out = []
    for entry in root.findall("a:entry", ATOM):
        raw_id = entry.findtext("a:id", default="", namespaces=ATOM)
        out.append(
            {
                "arxiv_id": normalize_arxiv_id(raw_id),
                "title": _clip(entry.findtext("a:title", default="", namespaces=ATOM), 200),
                "authors": [
                    a.findtext("a:name", default="", namespaces=ATOM)
                    for a in entry.findall("a:author", ATOM)
                ][:4],
                "published": (entry.findtext("a:published", default="", namespaces=ATOM) or "")[:10],
                "summary": _clip(entry.findtext("a:summary", default="", namespaces=ATOM)),
            }
        )
    return out


def search_arxiv_titles(query: str, max_results: int = 5, timeout: float = 20.0) -> list[dict]:
    """Like search_arxiv, but matches words in paper titles only (arXiv's ti: field). Ranks a known
    paper far higher than a full-text search when the query contains words from its title."""
    def ti_query(q: str, joiner: str) -> str:
        terms = [t for t in re.split(r"\s+", q.strip()) if t][:8]
        return f" {joiner} ".join(f"ti:{t}" for t in terms)

    def request(joiner: str) -> list[dict]:
        return _arxiv_request_raw(ti_query(query, joiner), max_results, timeout)

    # No OR fallback: OR over title words returns loosely related papers, which the model then cites.
    return request("AND")


def search_arxiv(query: str, max_results: int = 5, timeout: float = 20.0) -> list[dict]:
    # AND of keywords is precise but returns nothing for over-specific queries; fall back to OR.
    results = _arxiv_request(query, "AND", max_results, timeout)
    if not results:
        results = _arxiv_request(query, "OR", max_results, timeout)
    return results


def search_semantic_scholar(
    query: str, limit: int = 5, timeout: float = 20.0, api_key: str | None = None
) -> list[dict]:
    headers = {"x-api-key": api_key} if api_key else {}
    resp = _get(
        S2_URL,
        lambda: _wait_for_s2(bool(api_key)),
        params={
            "query": query,
            "limit": limit,
            "fields": "title,year,authors,abstract,externalIds,citationCount,url",
        },
        headers=headers,
        timeout=timeout,
    )
    out = []
    for p in resp.json().get("data", []) or []:
        ext = p.get("externalIds") or {}
        out.append(
            {
                "arxiv_id": ext.get("ArXiv"),
                "title": _clip(p.get("title"), 200),
                "authors": [a.get("name", "") for a in (p.get("authors") or [])][:4],
                "year": p.get("year"),
                "citations": p.get("citationCount"),
                "summary": _clip(p.get("abstract")),
                "url": p.get("url"),
            }
        )
    return out


_QUERY_PARAM = {
    "type": "string",
    "description": "2-5 specific keywords (method names, distinctive phrases). Not a full sentence.",
}
_COUNT_PARAM = {"type": "integer", "minimum": 1, "maximum": 10, "default": 5}

_ARXIV_TITLES_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_arxiv_titles",
        "description": "Search arXiv paper titles only. Use when you can guess words from the paper's title or name (e.g. a method name). Returns the same fields as search_arxiv.",
        "parameters": {
            "type": "object",
            "properties": {"query": _QUERY_PARAM, "max_results": _COUNT_PARAM},
            "required": ["query"],
        },
    },
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_arxiv",
            "description": "Search arXiv. Best first stop for ML/CS papers. Returns arxiv_id, title, authors, date, abstract snippet.",
            "parameters": {
                "type": "object",
                "properties": {"query": _QUERY_PARAM, "max_results": _COUNT_PARAM},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_semantic_scholar",
            "description": "Search Semantic Scholar. Use when arXiv misses, or to see citation counts. arxiv_id may be null.",
            "parameters": {
                "type": "object",
                "properties": {"query": _QUERY_PARAM, "max_results": _COUNT_PARAM},
                "required": ["query"],
            },
        },
    },
]


def tool_schemas(settings: Settings) -> list[dict[str, Any]]:
    """Tools offered to the model. Semantic Scholar only with an API key: without one, requests
    share a public pool and were mostly refused (HTTP 429) when this was tested on 2026-12-11."""
    by_name = {t["function"]["name"]: t for t in TOOL_SCHEMAS}
    tools = [by_name["search_arxiv"], _ARXIV_TITLES_SCHEMA]
    if settings.s2_api_key:
        tools.append(by_name["search_semantic_scholar"])
    return tools


def dispatch(name: str, args: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Run a tool by name. Never raises: failures come back as {"error": ...} for the model to see.
    The result carries "retries" (how many retries the call needed); the agent removes it before
    the model sees the result."""
    _Retries.reset()
    result = _dispatch(name, args, settings)
    result["retries"] = _Retries.count()
    return result


def _dispatch(name: str, args: dict[str, Any], settings: Settings) -> dict[str, Any]:
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return {"error": "missing or empty 'query' argument"}
    try:
        count = max(1, min(int(args.get("max_results", 5)), 10))
    except (TypeError, ValueError):
        count = 5
    try:
        if name == "search_arxiv":
            return {"results": search_arxiv(query, count, settings.http_timeout)}
        if name == "search_arxiv_titles":
            return {"results": search_arxiv_titles(query, count, settings.http_timeout)}
        if name == "search_semantic_scholar":
            if not settings.s2_api_key:
                return {"error": "search_semantic_scholar is not enabled (no S2_API_KEY)"}
            return {
                "results": search_semantic_scholar(
                    query, count, settings.http_timeout, settings.s2_api_key
                )
            }
    except httpx.HTTPStatusError as e:
        return {"error": f"{name} failed with HTTP {e.response.status_code}"}
    except (httpx.HTTPError, ET.ParseError) as e:
        return {"error": f"{name} failed: {type(e).__name__}"}
    return {"error": f"unknown tool '{name}'"}
