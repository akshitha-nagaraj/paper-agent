# paper-agent

A small research agent that answers questions about ML papers by searching arXiv, plus an eval harness that measures whether it finds and cites the right paper.

It is a plain tool-calling loop on the OpenAI SDK and works with any OpenAI-compatible endpoint (vLLM, Ollama, or the [vllm-prefix-router](https://github.com/akshitha-nagaraj/vllm-prefix-router)).

## Results

Model `qwen2.5:7b-instruct`, 4-bit (Q4_K_M), run locally through Ollama. 45 questions, split into dev (25) and test (20). All changes to the agent were made by looking at dev only, and the test split was run once with the final agent.

Test split (20 questions, 15 with an answer)

| | correct citation | said no match on no-answer questions |
|---|---|---|
| closed-book (same model, no tools) | 2/15 | 2/5 |
| agent | **6/15** | **5/5** |

By group on test, the agent got 1/5 famous, 1/5 paraphrased and 4/5 recent papers right. Closed-book got 0/5, 2/5 and 0/5. Closed-book claimed that 3 of the 5 invented papers exist and gave real arXiv IDs belonging to unrelated papers. The agent cited an ID that no search returned in 2 of 20 answers, for example "Attention is All You Need" with the wrong ID while listing near misses.

The set is small. On test one question is 7 points, and rerunning the same agent on dev moved the score by one question. Treat differences of one or two questions as noise.

What the numbers say

- Search helps most where the model's own knowledge stops. Recent (2025) papers go from 0/5 to 4/5.
- Search barely helps on paraphrased questions. arXiv's search matches words, and these questions share no words with the title.
- Famous papers still fail often, because the agent usually runs one search and the right paper is not in the top results.

What did not work (dev split)

Three changes were tried on dev, each run on all 25 dev questions.

| dev | correct citation (of 20) | said no match (of 5) |
|---|---|---|
| original agent | 8 (9 on a rerun) | 3 (4 on a rerun) |
| fix 1, strict answer check | 5 | 5 |
| fix 2, new prompt and title search, no check | 7 | 5 |
| fix 3, looser answer check, keeps the first answer if the check fails twice | 5 | 5 |

The answer check asks the same model a yes or no question about whether the cited paper is the one the question describes. Tested on its own against 48 dev answers whose correctness was known, the strict wording accepted only 2 of 9 correct papers and the looser wording accepted 7 of 9. Every rejection sends the agent to search again, and the second search usually found a worse paper. For a 4-bit 7B model the check cost more correct answers than it saved, so it is off by default (`VERIFY=1` turns it on). The final agent is fix 2. On test it scored the same as the original agent (6/15 and 5/5).

All runs, including the failed fixes, are in `results/runs/`. Hand labels for the no-answer questions are in `results/labels/no_answer.json`.

## How the agent works

1. The model turns the question into a few keywords and calls `search_arxiv`.
2. It can search again with different keywords, or call `search_arxiv_titles`, which searches paper titles only. Title search ranks a known paper much higher when the query contains words from its title.
3. A search the model already ran is not run again. The model is told to use different keywords instead.
4. After 6 steps the loop asks for a final answer with no tools offered. (Sending `tool_choice="none"` is not enough, because Ollama ignores it.)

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
