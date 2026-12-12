import json

import httpx
import pytest
import respx

from app import tools
from app.recorder import ToolRecorder, cache_key, make_tool_runner
from app.config import Settings
from tests.conftest import ARXIV_ATOM


def test_key_ignores_case_and_whitespace_but_not_count():
    a = cache_key("search_arxiv", {"query": "  PagedAttention   vLLM "})
    assert a == cache_key("search_arxiv", {"query": "pagedattention vllm", "max_results": 5})
    assert a != cache_key("search_arxiv", {"query": "pagedattention vllm", "max_results": 3})
    assert a != cache_key("search_semantic_scholar", {"query": "pagedattention vllm"})


@respx.mock
def test_record_then_replay_hits_network_once(tmp_path, settings):
    route = respx.get(tools.ARXIV_URL).mock(return_value=httpx.Response(200, text=ARXIV_ATOM))
    path = tmp_path / "cassette.json"
    rec = ToolRecorder(path, "record")
    first = rec("search_arxiv", {"query": "paged attention"}, settings)
    assert first["results"][0]["arxiv_id"] == "2309.06180"
    assert route.call_count == 1

    # A fresh process in replay mode reads the file and never touches the network.
    rep = ToolRecorder(path, "replay")
    again = rep("search_arxiv", {"query": "Paged  Attention"}, settings)
    # Same results; a replayed call reports no retries because it made no request.
    assert again == {k: v for k, v in first.items() if k != "retries"}
    assert route.call_count == 1
    assert rep.stats()["hits"] == 1 and rep.stats()["misses"] == 0


def test_replay_miss_is_an_error_and_counted(tmp_path, settings):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({}))
    rep = ToolRecorder(path, "replay")
    out = rep("search_arxiv", {"query": "never recorded"}, settings)
    assert "error" in out
    assert rep.stats()["misses"] == 1


@respx.mock
def test_errors_are_not_recorded(tmp_path, settings):
    respx.get(tools.ARXIV_URL).mock(return_value=httpx.Response(429))
    rec = ToolRecorder(tmp_path / "c.json", "record")
    out = rec("search_arxiv", {"query": "x"}, settings)
    assert "error" in out
    assert rec.stats()["recorded_queries"] == 0
    assert not (tmp_path / "c.json").exists()


def test_replay_requires_existing_file_and_valid_mode(tmp_path):
    with pytest.raises(FileNotFoundError):
        ToolRecorder(tmp_path / "missing.json", "replay")
    with pytest.raises(ValueError):
        ToolRecorder(tmp_path / "c.json", "bogus")


def test_make_tool_runner_defaults_to_live_dispatch(tmp_path):
    assert make_tool_runner(Settings()) is tools.dispatch
    runner = make_tool_runner(Settings(tool_cache_path=str(tmp_path / "c.json")))
    assert isinstance(runner, ToolRecorder)


def test_default_tool_budget_fits_4096_context():
    # 6 steps of tool output at ~4 chars/token must leave room for the system prompt and question.
    s = Settings()
    assert s.max_steps * s.max_tool_chars / 4 < 4096 - 600
