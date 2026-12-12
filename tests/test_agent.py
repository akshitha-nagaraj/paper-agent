import json

from app.agent import SYSTEM_PROMPT, run_agent
from tests.conftest import FakeClient, answer, tool_call


def fake_tool_runner(name, args, settings):
    return {"results": [{"arxiv_id": "2309.06180", "title": "PagedAttention"}]}


def test_tool_call_then_answer(settings):
    client = FakeClient(
        [
            tool_call("search_arxiv", json.dumps({"query": "paged attention"})),
            answer("PagedAttention [arXiv:2309.06180] (2023).", prompt=20, completion=8),
        ]
    )
    res = run_agent("which paper?", client=client, settings=settings, tool_runner=fake_tool_runner)

    assert res.stopped_reason == "answered"
    assert res.steps == 2
    assert res.cited_arxiv_ids == ["2309.06180"]
    assert res.retrieved_arxiv_ids == ["2309.06180"]
    assert res.tool_calls[0]["name"] == "search_arxiv" and res.tool_calls[0]["ok"]
    assert res.usage == {"prompt_tokens": 30, "completion_tokens": 13}

    # The tool result was fed back to the model, and the shared system prompt leads every request.
    second_call = client.calls[1]["messages"]
    assert second_call[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert second_call[-1]["role"] == "tool" and second_call[-1]["tool_call_id"] == "call_1"
    assert client.calls[0]["tool_choice"] == "auto"


def test_answer_without_tools(settings):
    client = FakeClient([answer("I could not find a confident match.")])
    res = run_agent("obscure?", client=client, settings=settings, tool_runner=fake_tool_runner)
    assert res.tool_calls == [] and res.cited_arxiv_ids == [] and res.steps == 1


def test_step_budget_forces_final_answer(settings):
    # max_steps=3: three tool-calling turns, then a forced answer with no tools offered.
    scripted = [tool_call("search_arxiv", '{"query": "x"}', call_id=f"c{i}") for i in range(3)]
    scripted.append(answer("Best guess [arXiv:2309.06180]."))
    client = FakeClient(scripted)
    res = run_agent("q", client=client, settings=settings, tool_runner=fake_tool_runner)

    assert res.stopped_reason == "max_steps"
    assert res.steps == 4
    assert "tools" not in client.calls[-1] and "tool_choice" not in client.calls[-1]
    assert res.cited_arxiv_ids == ["2309.06180"]


def test_invalid_tool_arguments_do_not_crash(settings):
    called = []

    def runner(name, args, s):
        called.append(name)
        return {"results": []}

    client = FakeClient([tool_call("search_arxiv", "{not json"), answer("No match.")])
    res = run_agent("q", client=client, settings=settings, tool_runner=runner)

    assert called == []  # tool never ran on garbage arguments
    assert res.tool_calls[0]["ok"] is False
    tool_msg = client.calls[1]["messages"][-1]
    assert json.loads(tool_msg["content"]) == {"error": "arguments were not valid JSON"}


def test_tool_errors_are_reported_to_model_not_raised(settings):
    runner = lambda name, args, s: {"error": "search_arxiv failed with HTTP 503"}
    client = FakeClient([tool_call("search_arxiv", '{"query": "x"}'), answer("Search is down.")])
    res = run_agent("q", client=client, settings=settings, tool_runner=runner)
    assert res.tool_calls[0]["ok"] is False and res.retrieved_arxiv_ids == []


def test_cited_ids_deduped_in_order(settings):
    text = "See [arXiv:2306.14048] and [arXiv:2404.14469], also arXiv:2306.14048 again."
    res = run_agent("q", client=FakeClient([answer(text)]), settings=settings)
    assert res.cited_arxiv_ids == ["2306.14048", "2404.14469"]


def test_fit_drops_whole_results_and_stays_valid_json():
    import json as _json

    from app.agent import _fit

    result = {"results": [{"arxiv_id": f"2301.0000{i}", "summary": "x" * 300} for i in range(5)]}
    out = _fit(result, 800)
    parsed = _json.loads(out)  # still valid JSON, not cut mid-object
    assert 0 < len(parsed["results"]) < 5
    assert parsed["results"][0]["arxiv_id"] == "2301.00000"  # most relevant kept first
    assert parsed["dropped_for_length"] is True
    assert len(out) <= 800


def test_fit_leaves_short_results_alone():
    import json as _json

    from app.agent import _fit

    result = {"results": [{"arxiv_id": "2301.00001"}]}
    assert _fit(result, 800) == _json.dumps(result)


def test_closed_book_offers_no_tools(settings):
    from app.agent import run_closed_book

    client = FakeClient([answer("LoRA [arXiv:2106.09685] (2021).")])
    res = run_closed_book("which paper?", client=client, settings=settings)
    assert "tools" not in client.calls[0]
    assert res.cited_arxiv_ids == ["2106.09685"] and res.retrieved_arxiv_ids == []


def _verifying(settings):
    from dataclasses import replace

    return replace(settings, verify=True, max_steps=6)


def test_check_sends_back_a_paper_that_does_not_match(settings):
    client = FakeClient([
        tool_call("search_arxiv", '{"query": "x"}'),
        answer("It is [arXiv:2309.06180]."),
        answer("NO"),  # the check rejects it
        answer("No matching paper was found."),  # the model gives up; nothing cited, accepted
    ])
    res = run_agent("q", client=client, settings=_verifying(settings), tool_runner=fake_tool_runner)
    assert res.verify_rejects == 1 and res.cited_arxiv_ids == []
    assert "Check failed" in client.calls[3]["messages"][-1]["content"]
    assert "tools" not in client.calls[2]  # the check itself is a plain yes/no question


def test_check_rejects_an_id_no_search_returned(settings):
    client = FakeClient([
        answer("It is [arXiv:1234.56789]."),  # no search at all
        tool_call("search_arxiv", '{"query": "x"}'),
        answer("It is [arXiv:2309.06180]."),
        answer("YES"),
    ])
    res = run_agent("q", client=client, settings=_verifying(settings), tool_runner=fake_tool_runner)
    assert res.verify_rejects == 1 and res.verify_accepts == 1
    assert res.cited_arxiv_ids == ["2309.06180"]


def test_repeated_search_is_not_run_twice(settings):
    calls = []

    def runner(name, args, s):
        calls.append(args)
        return {"results": []}

    client = FakeClient([
        tool_call("search_arxiv", '{"query": "x"}', call_id="a"),
        tool_call("search_arxiv", '{"query":  "X"}', call_id="b"),
        answer("No matching paper was found."),
    ])
    res = run_agent("q", client=client, settings=settings, tool_runner=runner)
    assert len(calls) == 1 and res.tool_calls[1]["duplicate"] is True
    assert "already ran this exact search" in client.calls[2]["messages"][-1]["content"]


def test_second_rejection_keeps_the_first_answer(settings):
    client = FakeClient([
        tool_call("search_arxiv", '{"query": "x"}', call_id="a"),
        answer("It is [arXiv:2309.06180]."),
        answer("NO"),
        tool_call("search_arxiv", '{"query": "y"}', call_id="b"),
        answer("Actually it is [arXiv:2309.06180] again, renamed."),
        answer("NO"),
    ])
    res = run_agent("q", client=client, settings=_verifying(settings), tool_runner=fake_tool_runner)
    assert res.verify_rejects == 2 and res.fell_back_to_first_answer
    assert res.answer == "It is [arXiv:2309.06180]."


def test_second_answer_that_abstains_is_kept(settings):
    client = FakeClient([
        tool_call("search_arxiv", '{"query": "x"}', call_id="a"),
        answer("It is [arXiv:2309.06180]."),
        answer("NO"),
        tool_call("search_arxiv", '{"query": "y"}', call_id="b"),
        answer("No matching paper was found. Closest is [arXiv:2309.06180]."),
        answer("NO"),
    ])
    res = run_agent("q", client=client, settings=_verifying(settings), tool_runner=fake_tool_runner)
    assert not res.fell_back_to_first_answer and res.answer.startswith("No matching paper")


def test_fallback_also_applies_when_the_budget_runs_out(settings):
    from dataclasses import replace

    client = FakeClient([
        tool_call("search_arxiv", '{"query": "x"}', call_id="a"),
        answer("It is [arXiv:2309.06180]."),
        answer("NO"),
        tool_call("search_arxiv", '{"query": "y"}', call_id="b"),
        answer("Forced: it is [arXiv:2309.06180], renamed."),  # no tools offered: budget is spent
        answer("NO"),
    ])
    res = run_agent("q", client=client, settings=replace(settings, verify=True, max_steps=3),
                    tool_runner=fake_tool_runner)
    assert res.stopped_reason == "max_steps" and res.fell_back_to_first_answer
    assert res.answer == "It is [arXiv:2309.06180]."
