import httpx
import respx
from fastapi.testclient import TestClient

from app import tools
from app.config import Settings
from app.main import app, get_client, get_settings
from tests.conftest import ARXIV_ATOM, FakeClient, answer, tool_call


def make_test_client(scripted):
    app.dependency_overrides[get_settings] = lambda: Settings(max_steps=3, llm_model="test-model")
    app.dependency_overrides[get_client] = lambda: FakeClient(scripted)
    return TestClient(app)


def teardown_function():
    app.dependency_overrides.clear()


def test_healthz():
    assert TestClient(app).get("/healthz").json() == {"status": "ok"}


@respx.mock
def test_ask_end_to_end_with_mocked_llm_and_arxiv():
    respx.get(tools.ARXIV_URL).mock(return_value=httpx.Response(200, text=ARXIV_ATOM))
    c = make_test_client(
        [
            tool_call("search_arxiv", '{"query": "paged attention"}'),
            answer("PagedAttention, 2023 [arXiv:2309.06180]."),
            answer("YES"),  # the check that the cited paper matches the question
        ]
    )
    r = c.post("/ask", json={"question": "Which paper introduced PagedAttention?"})
    body = r.json()
    assert r.status_code == 200
    assert body["cited_arxiv_ids"] == ["2309.06180"]
    assert body["retrieved_arxiv_ids"] == ["2309.06180"]
    assert body["stopped_reason"] == "answered"


def test_ask_rejects_short_question():
    c = make_test_client([])
    assert c.post("/ask", json={"question": "hi"}).status_code == 422
