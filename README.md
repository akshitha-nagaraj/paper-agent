# paper-agent

A small tool-calling research agent (arXiv + Semantic Scholar) with a labelled eval harness. It talks to **any OpenAI-compatible endpoint**, so you can point it at a single vLLM server, your `vllm-prefix-router`, or Ollama for local dev.

Why it exists: it is a realistic workload for a prefix-cache-aware router. Every request shares the same system prompt and tool schemas, then diverges. Running the same eval against the router vs. round-robin gives an application-level comparison (task accuracy plus latency), not just a synthetic benchmark.

## Status (work in progress)

- The agent runs against the real arXiv API and a local model (Qwen2.5-7B-Instruct, 4-bit Q4_K_M, through Ollama). Semantic Scholar is used only when `S2_API_KEY` is set.
- The eval set is 45 questions in 4 groups (famous, paraphrased, recent, no-answer), split into dev (25) and test (20). Every expected arXiv ID was checked against the arXiv API. See `eval/build/build_dataset.py`.
- Baseline runs of the original agent and of a closed-book baseline (same model, no tools) are in `results/runs/before-*`. A search fix is being developed on the dev split only. The test split is run once at the end.
- No final numbers yet. The question set is small, so one question is 4 to 7 percentage points depending on the split.

## Run

```bash
pip install -r requirements-dev.txt
pytest -q

export LLM_BASE_URL=http://localhost:8000/v1   # vLLM server, router, or Ollama (http://localhost:11434/v1)
export LLM_MODEL=<model name the endpoint serves>
export LLM_API_KEY=EMPTY
# optional: S2_API_KEY=...  (Semantic Scholar rate-limits unauthenticated requests hard)

uvicorn app.main:app --port 8080
curl -s localhost:8080/ask -H 'content-type: application/json' \
  -d '{"question": "Which paper introduced PagedAttention?"}' | jq
```

Config env vars: `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `MAX_STEPS` (6), `TEMPERATURE` (0), `HTTP_TIMEOUT`, `LLM_TIMEOUT`, `S2_API_KEY`.

## Eval

```bash
python -m eval.run_eval --tag baseline                    # one question at a time
python -m eval.run_eval --tag router-c8 --concurrency 8   # 8 concurrent agent sessions
```

Writes `eval/results/<tag>.json` (per-question records) and `<tag>.md` (summary table). Two metrics are kept separate on purpose:

- **retrieval hit**: the expected paper appeared in a tool result (did search work?)
- **citation hit**: the expected paper is cited in the final answer (did the model use it correctly?)

### Using it as a router benchmark

1. Run `--concurrency 8` (or higher) against the router, then against round-robin, same model and dataset, different `--tag`.
2. Compare latency p50/p95 and wall time. Accuracy should match; if it does not, that is a finding too.
3. **Grow the shared prefix first.** The system prompt here is only a few hundred tokens, so prefix caching will barely matter. Your router's gains showed up once prompts outgrew one replica's cache. Add few-shot examples and longer tool documentation until the shared prefix is a few thousand tokens.

## Layout

```
app/tools.py      arXiv + Semantic Scholar clients, tool schemas, dispatch (never raises)
app/agent.py      tool-calling loop, step budget, structured logs, result object
app/main.py       FastAPI: POST /ask, GET /healthz
eval/             dataset.jsonl, run_eval.py
tests/            offline: mocked LLM, mocked HTTP (respx)
```

Design notes:
- Plain OpenAI SDK loop, no LangChain: fewer moving parts and easier to explain line by line. If you want LangChain on the resume for real, port `agent.py` to it deliberately rather than listing it unused.
- Tool failures come back to the model as `{"error": ...}` instead of raising, so one flaky API call does not kill a session.
- When the step budget runs out the loop forces a final answer with `tool_choice="none"` and records `stopped_reason: "max_steps"`.
- Logs are one JSON object per line (`agent.start`, `tool.call`, `agent.done`) with a request id.

## Before this goes on a resume

- [ ] Run the eval against a real endpoint and keep the results files.
- [ ] Add 15+ harder questions and re-run.
- [ ] Run the router vs. round-robin comparison with a larger shared prefix.
- [ ] Read every file and be able to explain the loop, the metrics, and the failure handling without notes.
- [ ] Only then write the bullet, with numbers from your own run.

## Repeatable runs: record and replay tool results

Live arXiv / Semantic Scholar calls vary run to run (latency, rate limits, ranking), which buries any
difference between routers or models. Record each tool result once, then replay it:

    TOOL_CACHE=eval/cassette.json TOOL_CACHE_MODE=record python -m eval.run_eval --tag record
    TOOL_CACHE=eval/cassette.json TOOL_CACHE_MODE=replay python -m eval.run_eval --tag cache-aware

- `record` saves each (tool, query, count) result the first time it is seen. Errors are never saved.
- `replay` serves only saved results. A query that was never recorded returns an error to the model and is
  counted as a **miss**. The results file prints hits, misses and live calls. If misses are not near zero,
  the model is asking different questions under different routers, so the runs are not comparable.
- Replay removes tool latency from the measurement, which is the point when comparing routers, but it also
  means latency numbers no longer describe a real deployment.
- Set `TOOL_CACHE` on the API server too if you want `/ask` to use the same recording.

Tool results are capped at `MAX_TOOL_CHARS` (default 2000, about 500 tokens). When a result is too long the
last results are dropped whole, so the model always sees valid JSON with complete records. Six steps of tool
output then fit a 4096-token context. Raise it together with `--max-model-len` on the vLLM side.
