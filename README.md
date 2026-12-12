# paper-agent

A small research agent that answers questions about ML papers by searching arXiv, plus an eval harness that measures whether it finds and cites the right paper.

It is a plain tool-calling loop on the OpenAI SDK and works with any OpenAI-compatible endpoint (vLLM, Ollama, or the [vllm-prefix-router](https://github.com/akshitha-nagaraj/vllm-prefix-router)).

## Status

Work in progress. Baseline runs are done and a search fix is being developed on the dev split. The test split is run once, at the end, and reported separately. There are no final numbers yet.

## How the agent works

1. The model turns the question into a few keywords and calls `search_arxiv`.
2. It can search again with different keywords, or call `search_arxiv_titles`, which searches paper titles only. Title search ranks a known paper much higher when the query contains words from its title.
3. When the model answers, the first paper it cites is checked before the answer is accepted. If no search returned that ID, the answer is sent back. Otherwise the model gets a separate yes or no question comparing the question with the paper's title and abstract, and a NO sends the answer back with a note to keep looking. After two rejections the answer is accepted as it is.
4. A search the model already ran is not run again. The model is told to use different keywords instead.
5. After 6 steps the loop asks for a final answer with no tools offered. (Sending `tool_choice="none"` is not enough, because Ollama ignores it.)

Other choices that affect the model's behaviour

- Temperature 0.
- Tool results are capped at 2000 characters. Whole results are dropped from the end, so the model always sees valid JSON. This keeps a full session inside a 4096-token context.
- Tool failures come back to the model as an error message rather than ending the session. Rate-limited and failed requests are retried with backoff first, and arXiv requests are spaced 3 seconds apart, as arXiv's API terms ask.

## Eval

The question set (`eval/dataset_v1.jsonl`, built by `eval/build/build_dataset.py`) has 45 questions in four groups.

| group | n | what it tests |
|---|---|---|
| famous | 15 | well-known papers, asked by description |
| paraphrased | 10 | well-known papers, described without any words from the title |
| recent | 10 | 2025 papers, published after the model was trained |
| no-answer | 10 | invented papers that do not exist, where the right answer is to say so |

Every expected arXiv ID was checked against the arXiv API. The recent questions were written from the papers' abstracts, which arXiv's search indexes, so word overlap makes them easier to retrieve than a real user's question would be.

The set is split into dev (25) and test (20). The agent is changed using the dev split only. The set is small, so one question moves a score by 4 to 7 percentage points.

Metrics, reported separately for each group

- **correct citation** means the answer cites the expected paper.
- **retrieval hit** means the expected paper appeared in some search result. Comparing it with correct citation separates search failures from answer failures.
- **cited an ID no search returned** means the ID came from the model, not from a search.
- **real but wrong paper cited** means the answer cites a real arXiv paper that is not the expected one. In practice this is how a 7B model hallucinates. Almost every plausible arXiv ID belongs to some real paper, so checking whether cited IDs exist catches almost nothing.
- **abstained** applies to no-answer questions and means the answer says no matching paper exists. These are labelled by hand (`results/labels/no_answer.json`), because a good abstention may still list the closest papers with their IDs.

A closed-book baseline (`--closed-book`, same model, no tools) shows what the model knows without searching.

## Run

```bash
pip install -r requirements-dev.txt
pytest -q

export LLM_BASE_URL=http://localhost:11434/v1   # any OpenAI-compatible endpoint
export LLM_MODEL=qwen2.5:7b-instruct
export LLM_API_KEY=EMPTY

uvicorn app.main:app --port 8080
curl -s localhost:8080/ask -H 'content-type: application/json' \
  -d '{"question": "Which paper introduced PagedAttention?"}' | jq
```

To run the eval

```bash
python -m eval.run_eval --split dev --tag my-run
python -m eval.run_eval --split dev --tag my-run-closed-book --closed-book
python -m eval.score eval/results/my-run.json
```

The test split also needs `--final`, so it is not run by accident.

Search results change from run to run. Set `TOOL_CACHE=eval/cassette.json` to record each search result the first time it is seen and reuse it after that, so two runs see the same results for the same query. `TOOL_CACHE_MODE=replay` serves recorded results only.

## Layout

```
app/agent.py      tool-calling loop, answer check, step budget
app/tools.py      arXiv search, retries, rate limiting
app/main.py       FastAPI with POST /ask
eval/             dataset, dataset builder, run_eval.py, score.py
results/          kept runs and hand labels
tests/            offline tests with a mocked model and mocked HTTP
```
