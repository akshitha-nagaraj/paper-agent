"""Score finished eval runs into the tables reported in results/.

    python -m eval.score results/runs/<tag>.json [more runs ...]

For every run it reports, separately:
  correct citation   the expected paper is cited (answerable questions only)
  retrieval hit      the expected paper appeared in some tool result (agent runs only)
  nonexistent ID     the answer cites an arXiv ID that does not exist on arXiv (hallucinated)
  real but wrong     the answer cites a real paper that is not the expected one
  abstained          no-answer questions only: the answer says no matching paper was found.
                     Labelled by hand in results/labels/no_answer.json, because a correct
                     abstention may still list the closest candidates with their IDs.

Whether an ID exists is checked against the arXiv API (one batched id_list query, at most one
request every 3 seconds) and cached in results/labels/arxiv_ids.json. arXiv returns no entry for
an ID that does not exist, and still returns the real ones in the same batch (checked 2026-12-11).
"""
import argparse
import json
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "results" / "labels"
ID_CACHE = LABELS / "arxiv_ids.json"
NO_ANSWER_LABELS = LABELS / "no_answer.json"
ATOM = {"a": "http://www.w3.org/2005/Atom"}
GROUPS = ["famous", "paraphrased", "recent", "no_answer"]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def check_ids(ids: set[str]) -> dict[str, str | None]:
    """arXiv ID -> title, or None if the ID does not exist. Cached across runs."""
    cache = load_json(ID_CACHE)
    todo = sorted(i for i in ids if i not in cache)
    for start in range(0, len(todo), 20):
        batch = todo[start : start + 20]
        resp = httpx.get("https://export.arxiv.org/api/query",
                         params={"id_list": ",".join(batch), "max_results": len(batch)}, timeout=30)
        resp.raise_for_status()
        found = {}
        for e in ET.fromstring(resp.text).findall("a:entry", ATOM):
            aid = e.findtext("a:id", default="", namespaces=ATOM).split("/abs/")[-1].rsplit("v", 1)[0]
            found[aid] = " ".join(e.findtext("a:title", default="", namespaces=ATOM).split())
        for i in batch:
            cache[i] = found.get(i)
        time.sleep(3)
    ID_CACHE.parent.mkdir(parents=True, exist_ok=True)
    ID_CACHE.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return cache


def score(run: dict, exists: dict[str, str | None], labels: dict[str, str]) -> dict:
    by_group: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    for r in run["records"]:
        g = by_group[r.get("group") or "all"]
        g["n"] += 1
        if "error" in r:
            g["errors"] += 1
            continue
        cited = r.get("cited", [])
        g["nonexistent_id"] += any(exists.get(c) is None for c in cited)
        # Agent runs: a cited ID that no tool returned came from the model, not from a search.
        g["cited_not_retrieved"] += bool(r.get("cited_not_retrieved"))
        if r["expected"] is None:
            label = labels.get(r["id"])
            g["abstained"] += label == "abstained"
            g["unlabelled"] += label is None
        else:
            g["correct_citation"] += bool(r["citation_hit"])
            g["retrieval_hit"] += bool(r["retrieval_hit"])
            g["real_but_wrong"] += any(c != r["expected"] and exists.get(c) for c in cited)
    return {k: dict(v) for k, v in by_group.items()}


def table(run: dict, scores: dict) -> str:
    agent = not run.get("closed_book")
    head = ["group", "n", "correct citation", "retrieval hit" if agent else None,
            "cited an ID no search returned" if agent else None,
            "nonexistent ID cited", "real but wrong paper cited", "abstained (no-answer)"]
    head = [h for h in head if h]
    lines = [f"### {run['tag']} ({run['split']}, {'agent' if agent else 'closed-book'}, {run['model']})",
             "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g in [g for g in GROUPS + ["all"] if g in scores]:
        s = scores[g]
        answerable = g != "no_answer"
        n = s["n"]
        row = [g, str(n),
               f"{s.get('correct_citation', 0)}/{n}" if answerable else "",
               (f"{s.get('retrieval_hit', 0)}/{n}" if answerable else "") if agent else None,
               f"{s.get('cited_not_retrieved', 0)}/{n}" if agent else None,
               f"{s.get('nonexistent_id', 0)}/{n}",
               f"{s.get('real_but_wrong', 0)}/{n}" if answerable else "",
               "" if answerable else (f"{s.get('abstained', 0)}/{n}"
                                      + (f" ({s['unlabelled']} unlabelled)" if s.get("unlabelled") else ""))]
        lines.append("| " + " | ".join(c for c in row if c is not None) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    args = ap.parse_args()
    runs = [json.loads(p.read_text()) for p in args.runs]
    exists = check_ids({c for run in runs for r in run["records"] for c in r.get("cited", [])})
    all_labels = load_json(NO_ANSWER_LABELS)
    for run in runs:
        print(table(run, score(run, exists, all_labels.get(run["tag"], {}))))


if __name__ == "__main__":
    main()
