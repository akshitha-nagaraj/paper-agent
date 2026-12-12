"""Record and replay tool results so runs are repeatable.

Live arXiv / Semantic Scholar calls vary run to run (latency, rate limits, ranking changes). For a fair
comparison between routers or models, record each (tool, query) result once, then replay it:

    TOOL_CACHE=eval/cassette.json TOOL_CACHE_MODE=record  python -m eval.run_eval --tag record
    TOOL_CACHE=eval/cassette.json TOOL_CACHE_MODE=replay  python -m eval.run_eval --tag cache-aware

record: use a saved result if there is one, otherwise call the live API and save it (errors are never saved).
replay: only saved results; a query that was never recorded returns an error to the model and is counted
        as a miss. Replay is only a fair comparison if misses stay near zero: if the model writes
        different queries under different routers, the runs are no longer seeing the same data.
"""
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable

from .config import Settings
from .tools import dispatch

MODES = ("record", "replay")


def cache_key(name: str, args: dict[str, Any]) -> str:
    query = " ".join(str(args.get("query", "")).lower().split())
    try:
        count = max(1, min(int(args.get("max_results", 5)), 10))
    except (TypeError, ValueError):
        count = 5
    return f"{name}|{query}|{count}"


class ToolRecorder:
    def __init__(self, path: str | Path, mode: str = "record", live: Callable = dispatch):
        if mode not in MODES:
            raise ValueError(f"TOOL_CACHE_MODE must be one of {MODES}, got {mode!r}")
        self.path = Path(path)
        self.mode = mode
        self.live = live
        self.hits = 0
        self.misses = 0  # replay only: queries with no recording
        self.live_calls = 0  # record only: queries that went to the real API
        self._lock = threading.Lock()
        self._store: dict[str, Any] = {}
        if self.path.exists():
            self._store = json.loads(self.path.read_text() or "{}")
        elif mode == "replay":
            raise FileNotFoundError(f"replay mode needs an existing recording: {self.path}")

    def __call__(self, name: str, args: dict[str, Any], settings: Settings) -> dict[str, Any]:
        key = cache_key(name, args)
        with self._lock:
            if key in self._store:
                self.hits += 1
                return self._store[key]
            if self.mode == "replay":
                self.misses += 1
                return {"error": "no recorded result for this query"}
        result = self.live(name, args, settings)  # network call: do not hold the lock
        with self._lock:
            self.live_calls += 1
            if "error" not in result:
                self._store[key] = {k: v for k, v in result.items() if k != "retries"}
                self._save()
        return result

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._store, indent=1, sort_keys=True))
        os.replace(tmp, self.path)

    def stats(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "recorded_queries": len(self._store),
            "hits": self.hits,
            "misses": self.misses,
            "live_calls": self.live_calls,
        }


def make_tool_runner(settings: Settings) -> Callable[[str, dict, Settings], dict]:
    if not settings.tool_cache_path:
        return dispatch
    return ToolRecorder(settings.tool_cache_path, settings.tool_cache_mode)
