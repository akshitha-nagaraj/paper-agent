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
    _wait_for_arxiv()
    resp = httpx.get(
        ARXIV_URL,
        params={
            "search_query": _arxiv_query(query, joiner),
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
        },
        timeout=timeout,
        follow_redirects=True,
    )
    resp.raise_for_status()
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
    resp = httpx.get(
        S2_URL,
        params={
            "query": query,
            "limit": limit,
            "fields": "title,year,authors,abstract,externalIds,citationCount,url",
        },
        headers=headers,
        timeout=timeout,
    )
    resp.raise_for_status()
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


def dispatch(name: str, args: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Run a tool by name. Never raises: failures come back as {"error": ...} for the model to see."""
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
        if name == "search_semantic_scholar":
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
