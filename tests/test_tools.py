import time
import httpx
import respx

from app import tools
from app.config import Settings
from tests.conftest import ARXIV_ATOM, EMPTY_ATOM


def test_normalize_arxiv_id():
    assert tools.normalize_arxiv_id("http://arxiv.org/abs/2309.06180v2") == "2309.06180"
    assert tools.normalize_arxiv_id("arXiv:1706.03762v5") == "1706.03762"
    assert tools.normalize_arxiv_id("2306.14048") == "2306.14048"


@respx.mock
def test_search_arxiv_parses_entries():
    respx.get(tools.ARXIV_URL).mock(return_value=httpx.Response(200, text=ARXIV_ATOM))
    out = tools.search_arxiv("paged attention kv cache")
    assert len(out) == 1
    p = out[0]
    assert p["arxiv_id"] == "2309.06180"
    assert p["title"].endswith("with PagedAttention")  # newline whitespace collapsed
    assert "\n" not in p["summary"]
    assert p["authors"] == ["Woosuk Kwon", "Zhuohan Li"]
    assert p["published"] == "2023-09-12"


@respx.mock
def test_search_arxiv_falls_back_from_and_to_or():
    route = respx.get(tools.ARXIV_URL).mock(
        side_effect=[httpx.Response(200, text=EMPTY_ATOM), httpx.Response(200, text=ARXIV_ATOM)]
    )
    out = tools.search_arxiv("paged attention kv cache")
    assert len(out) == 1
    assert route.call_count == 2
    first = route.calls[0].request.url.params["search_query"]
    second = route.calls[1].request.url.params["search_query"]
    assert " AND " in first and " OR " in second


@respx.mock
def test_search_semantic_scholar_parses_and_sends_key():
    route = respx.get(tools.S2_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "title": "SnapKV",
                        "year": 2024,
                        "authors": [{"name": "Yuhong Li"}],
                        "abstract": "KV cache compression.",
                        "externalIds": {"ArXiv": "2404.14469"},
                        "citationCount": 100,
                        "url": "https://example.org/p",
                    },
                    {"title": "No arxiv", "externalIds": None, "authors": None},
                ]
            },
        )
    )
    out = tools.search_semantic_scholar("snapkv", api_key="k")
    assert out[0]["arxiv_id"] == "2404.14469"
    assert out[1]["arxiv_id"] is None
    assert route.calls[0].request.headers["x-api-key"] == "k"


def test_dispatch_validates_arguments():
    s = Settings()
    assert "error" in tools.dispatch("search_arxiv", {}, s)
    assert "error" in tools.dispatch("search_arxiv", {"query": "   "}, s)
    assert "unknown tool" in tools.dispatch("nope", {"query": "x"}, s)["error"]


@respx.mock
def test_dispatch_turns_http_failures_into_error_results():
    respx.get(tools.S2_URL).mock(return_value=httpx.Response(429))
    out = tools.dispatch("search_semantic_scholar", {"query": "x"}, Settings(s2_api_key="k"))
    assert out == {"error": "search_semantic_scholar failed with HTTP 429", "retries": tools.MAX_ATTEMPTS - 1}


@respx.mock
def test_dispatch_clamps_max_results():
    route = respx.get(tools.ARXIV_URL).mock(return_value=httpx.Response(200, text=ARXIV_ATOM))
    tools.dispatch("search_arxiv", {"query": "x", "max_results": 999}, Settings())
    assert route.calls[0].request.url.params["max_results"] == "10"


def test_arxiv_requests_are_spaced(monkeypatch):
    from app import tools

    monkeypatch.setattr(tools, "ARXIV_MIN_INTERVAL_S", 0.2)
    monkeypatch.setattr(tools, "_arxiv_last", 0.0)
    t0 = time.monotonic()
    for _ in range(3):
        tools._wait_for_arxiv()
    assert time.monotonic() - t0 >= 0.4  # the 2nd and 3rd calls each waited


@respx.mock
def test_rate_limited_call_is_retried_and_counted(settings):
    route = respx.get(tools.S2_URL).mock(side_effect=[
        httpx.Response(429), httpx.Response(503),
        httpx.Response(200, json={"data": [{"title": "T", "externalIds": {"ArXiv": "2106.09685"}}]}),
    ])
    out = tools.dispatch("search_semantic_scholar", {"query": "lora"}, Settings(s2_api_key="k"))
    assert route.call_count == 3
    assert out["retries"] == 2 and out["results"][0]["arxiv_id"] == "2106.09685"


@respx.mock
def test_retries_give_up_with_an_error_not_an_exception(settings):
    respx.get(tools.S2_URL).mock(return_value=httpx.Response(429))
    out = tools.dispatch("search_semantic_scholar", {"query": "lora"}, Settings(s2_api_key="k"))
    assert out["error"] == "search_semantic_scholar failed with HTTP 429"
    assert out["retries"] == tools.MAX_ATTEMPTS - 1


@respx.mock
def test_client_errors_are_not_retried(settings):
    route = respx.get(tools.ARXIV_URL).mock(return_value=httpx.Response(400))
    out = tools.dispatch("search_arxiv", {"query": "x"}, settings)
    assert route.call_count == 1 and "HTTP 400" in out["error"] and out["retries"] == 0


def test_semantic_scholar_is_offered_only_with_a_key():
    names = lambda s: [t["function"]["name"] for t in tools.tool_schemas(s)]  # noqa: E731
    assert names(Settings()) == ["search_arxiv", "search_arxiv_titles"]
    assert "search_semantic_scholar" in names(Settings(s2_api_key="k"))
    out = tools.dispatch("search_semantic_scholar", {"query": "x"}, Settings())
    assert "not enabled" in out["error"]


@respx.mock
def test_title_search_uses_the_title_field(settings):
    route = respx.get(tools.ARXIV_URL).mock(return_value=httpx.Response(200, text=ARXIV_ATOM))
    out = tools.dispatch("search_arxiv_titles", {"query": "paged attention"}, settings)
    assert route.calls[0].request.url.params["search_query"] == "ti:paged AND ti:attention"
    assert out["results"][0]["arxiv_id"] == "2309.06180"
