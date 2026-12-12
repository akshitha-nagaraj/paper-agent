import json
from pathlib import Path

import httpx
import respx

from app import tools
from eval.run_eval import evaluate_one, load_dataset, percentile, summarize
from tests.conftest import ARXIV_ATOM, FakeClient, answer, tool_call


def test_dataset_is_well_formed():
    rows = load_dataset(Path("eval/dataset.jsonl"), None)
    assert len(rows) >= 10
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert set(r) >= {"id", "question", "expected_arxiv_id", "expected_title"}
        assert r["expected_title"].split(":")[0].lower() not in r["question"].lower()


def test_percentile_nearest_rank():
    assert percentile([], 50) == 0.0
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile([1, 2, 3, 4], 95) == 4


@respx.mock
def test_evaluate_one_separates_retrieval_from_citation(settings):
    respx.get(tools.ARXIV_URL).mock(return_value=httpx.Response(200, text=ARXIV_ATOM))
    # Search surfaces the right paper but the model cites a different one:
    # retrieval hit, citation miss. That split is what tells you where the failure is.
    client = FakeClient(
        [tool_call("search_arxiv", json.dumps({"query": "x"})), answer("It is [arXiv:1706.03762].")]
    )
    row = {"id": "q", "question": "?", "expected_arxiv_id": "2309.06180"}
    rec = evaluate_one(row, client, settings)
    assert rec["retrieval_hit"] is True
    assert rec["citation_hit"] is False
    assert rec["cited"] == ["1706.03762"]


def test_evaluate_one_records_errors_instead_of_raising(settings):
    class Boom:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    raise RuntimeError("backend down")

    rec = evaluate_one({"id": "q", "question": "?", "expected_arxiv_id": "x"}, Boom, settings)
    assert rec["error"].startswith("RuntimeError")


def test_summarize():
    recs = [
        {"retrieval_hit": True, "citation_hit": True, "steps": 2, "n_tool_calls": 1,
         "latency_s": 1.0, "prompt_tokens": 10, "completion_tokens": 5, "stopped_reason": "answered"},
        {"retrieval_hit": True, "citation_hit": False, "steps": 4, "n_tool_calls": 3,
         "latency_s": 3.0, "prompt_tokens": 20, "completion_tokens": 7, "stopped_reason": "max_steps"},
        {"id": "x", "error": "boom"},
    ]
    s = summarize(recs, 5.0)
    assert s["n"] == 3 and s["errors"] == 1
    # The crashed question counts as a miss: 2 of 3 retrieved, 1 of 3 cited.
    assert s["retrieval_hit_rate"] == 0.667 and s["citation_hit_rate"] == 0.333
    assert s["max_steps_hit"] == 1 and s["prompt_tokens"] == 30


def test_errors_count_as_misses_and_unretrieved_citations_are_flagged():
    ok = {"retrieval_hit": True, "citation_hit": True, "steps": 2, "n_tool_calls": 1,
          "latency_s": 1.0, "prompt_tokens": 1, "completion_tokens": 1, "stopped_reason": "answered",
          "cited": ["2309.06180", "9999.99999"], "cited_not_retrieved": ["9999.99999"]}
    s = summarize([ok, {"id": "q2", "error": "boom"}], wall_s=1.0)
    assert s["retrieval_hit_rate"] == 0.5 and s["citation_hits"] == 1
    assert s["citation_grounded_rate"] == 0.5 and s["answers_citing_unretrieved"] == 1


def test_score_separates_correct_wrong_and_nonexistent_ids():
    from eval.score import score

    run = {"records": [
        {"id": "a", "group": "famous", "expected": "1706.03762", "citation_hit": True,
         "retrieval_hit": True, "cited": ["1706.03762"]},
        {"id": "b", "group": "famous", "expected": "2106.09685", "citation_hit": False,
         "retrieval_hit": False, "cited": ["2106.05162", "2399.99999"]},
        {"id": "n", "group": "no_answer", "expected": None, "citation_hit": None,
         "retrieval_hit": None, "cited": ["2399.99999"]},
    ]}
    exists = {"1706.03762": "Attention", "2106.05162": "Something real", "2399.99999": None}
    s = score(run, exists, {"n": "claimed"})
    assert s["famous"]["correct_citation"] == 1 and s["famous"]["real_but_wrong"] == 1
    assert s["famous"]["nonexistent_id"] == 1
    assert s["no_answer"]["nonexistent_id"] == 1 and s["no_answer"]["abstained"] == 0


def test_test_split_needs_final_flag(monkeypatch):
    import sys

    import pytest

    from eval import run_eval

    monkeypatch.setattr(sys, "argv", ["run_eval", "--split", "test", "--tag", "x"])
    with pytest.raises(SystemExit):
        run_eval.main()
