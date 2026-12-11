"""Run the agent over a labelled question set and report retrieval/citation hit rate and latency.

    python -m eval.run_eval --tag baseline
    python -m eval.run_eval --tag router-c8 --concurrency 8   # concurrent sessions = router workload

Two metrics are kept separate on purpose:
  retrieval_hit: the expected paper appeared in any tool result (did search work?)
  citation_hit:  the expected paper is cited in the final answer (did the model use it correctly?)
"""
import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.agent import make_client, run_agent, run_closed_book
from app.config import Settings
from app.logging_setup import setup_logging
from app.recorder import ToolRecorder, make_tool_runner
from app.tools import dispatch

HERE = Path(__file__).parent


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def load_dataset(path: Path, limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def evaluate_one(row: dict, client, settings: Settings, tool_runner=dispatch, runner=run_agent) -> dict:
    try:
        res = runner(row["question"], client=client, settings=settings, tool_runner=tool_runner)
    except Exception as e:  # keep the run going; errors are counted, not hidden
        return {"id": row["id"], "error": f"{type(e).__name__}: {e}"}
    exp = row["expected_arxiv_id"]
    unretrieved = [c for c in res.cited_arxiv_ids if c not in res.retrieved_arxiv_ids]
    return {
        "id": row["id"],
        "expected": exp,
        "retrieval_hit": exp in res.retrieved_arxiv_ids,
        "citation_hit": exp in res.cited_arxiv_ids,
        "steps": res.steps,
        "n_tool_calls": len(res.tool_calls),
        "latency_s": res.latency_s,
        "prompt_tokens": res.usage["prompt_tokens"],
        "completion_tokens": res.usage["completion_tokens"],
        "stopped_reason": res.stopped_reason,
        "cited": res.cited_arxiv_ids,
        # Cited IDs that no tool result contained: invented, or recalled from training data.
        "cited_not_retrieved": unretrieved,
        "answer": res.answer,  # kept so every score can be checked by reading the answer
    }


def summarize(records: list[dict], wall_s: float) -> dict:
    ok = [r for r in records if "error" not in r]
    n = len(records)
    lat = [r["latency_s"] for r in ok]
    cited = sum(len(r.get("cited", [])) for r in ok)
    return {
        "n": n,
        "errors": n - len(ok),
        # Over all questions: a question that crashed counts as a miss, not as absent.
        "retrieval_hits": sum(r["retrieval_hit"] for r in ok),
        "citation_hits": sum(r["citation_hit"] for r in ok),
        "retrieval_hit_rate": round(sum(r["retrieval_hit"] for r in ok) / max(1, n), 3),
        "citation_hit_rate": round(sum(r["citation_hit"] for r in ok) / max(1, n), 3),
        # Share of all citations that some tool result actually returned.
        "citation_grounded_rate": round(
            (cited - sum(len(r.get("cited_not_retrieved", [])) for r in ok)) / cited, 3) if cited else None,
        "answers_citing_unretrieved": sum(bool(r.get("cited_not_retrieved")) for r in ok),
        "mean_steps": round(sum(r["steps"] for r in ok) / max(1, len(ok)), 2),
        "mean_tool_calls": round(sum(r["n_tool_calls"] for r in ok) / max(1, len(ok)), 2),
        "latency_p50_s": round(percentile(lat, 50), 3),
        "latency_p95_s": round(percentile(lat, 95), 3),
        "prompt_tokens": sum(r["prompt_tokens"] for r in ok),
        "completion_tokens": sum(r["completion_tokens"] for r in ok),
        "max_steps_hit": sum(r["stopped_reason"] == "max_steps" for r in ok),
        "wall_s": round(wall_s, 2),
    }


def to_markdown(tag: str, settings: Settings, concurrency: int, s: dict, cache: dict | None = None) -> str:
    cache_line = (
        [f"tool cache: {cache['mode']}, {cache['hits']} hits, {cache['misses']} misses, "
         f"{cache['live_calls']} live calls", ""]
        if cache
        else []
    )
    return "\n".join(
        [
            f"### {tag}",
            f"model `{settings.llm_model}` at `{settings.llm_base_url}`, concurrency {concurrency}, "
            f"max_steps {settings.max_steps}",
            "",
            *cache_line,
            "| metric | value |",
            "|---|---|",
            f"| questions (errors) | {s['n']} ({s['errors']}) |",
            f"| retrieval hits | {s['retrieval_hits']}/{s['n']} ({s['retrieval_hit_rate']}) |",
            f"| citation hits | {s['citation_hits']}/{s['n']} ({s['citation_hit_rate']}) |",
            f"| citations found in tool results | {s['citation_grounded_rate']} |",
            f"| answers citing an ID no tool returned | {s['answers_citing_unretrieved']} |",
            f"| mean steps / tool calls | {s['mean_steps']} / {s['mean_tool_calls']} |",
            f"| latency p50 / p95 (s) | {s['latency_p50_s']} / {s['latency_p95_s']} |",
            f"| prompt / completion tokens | {s['prompt_tokens']} / {s['completion_tokens']} |",
            f"| hit step budget | {s['max_steps_hit']} |",
            f"| wall time (s) | {s['wall_s']} |",
            "",
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=HERE / "dataset.jsonl")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--closed-book", action="store_true",
                    help="baseline: same model, no tools (retrieval metrics do not apply)")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = ap.parse_args()

    setup_logging("WARNING")
    settings = Settings.from_env()
    client = make_client(settings)
    tool_runner = make_tool_runner(settings)
    runner = run_closed_book if args.closed_book else run_agent
    rows = load_dataset(args.dataset, args.limit)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        records = list(pool.map(lambda r: evaluate_one(r, client, settings, tool_runner, runner), rows))
    summary = summarize(records, time.perf_counter() - t0)

    cache = tool_runner.stats() if isinstance(tool_runner, ToolRecorder) else None
    if cache:
        summary["tool_cache"] = cache
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.tag}.json").write_text(
        json.dumps({"tag": args.tag, "summary": summary, "records": records}, indent=2)
    )
    md = to_markdown(args.tag, settings, args.concurrency, summary, cache)
    (args.out_dir / f"{args.tag}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
