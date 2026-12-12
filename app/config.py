import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Any OpenAI-compatible endpoint works: a vLLM server, your prefix router, Ollama, etc.
    llm_base_url: str = "http://localhost:8000/v1"
    llm_model: str = "default"
    llm_api_key: str = "EMPTY"
    max_steps: int = 6
    temperature: float = 0.0
    http_timeout: float = 20.0
    llm_timeout: float = 120.0
    # ~500 tokens per tool result, so 6 steps of tool output (~3000 tokens) fit a 4096-token context.
    max_tool_chars: int = 2000
    s2_api_key: str | None = None
    tool_cache_path: str | None = None  # set to record/replay tool results (see app/recorder.py)
    tool_cache_mode: str = "record"
    # Check the paper an answer cites against the question before accepting the answer.
    verify: bool = False  # off by default: on dev it cost more correct answers than it saved

    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        return cls(
            llm_base_url=os.getenv("LLM_BASE_URL", d.llm_base_url),
            llm_model=os.getenv("LLM_MODEL", d.llm_model),
            llm_api_key=os.getenv("LLM_API_KEY", d.llm_api_key),
            max_steps=int(os.getenv("MAX_STEPS", d.max_steps)),
            temperature=float(os.getenv("TEMPERATURE", d.temperature)),
            http_timeout=float(os.getenv("HTTP_TIMEOUT", d.http_timeout)),
            llm_timeout=float(os.getenv("LLM_TIMEOUT", d.llm_timeout)),
            max_tool_chars=int(os.getenv("MAX_TOOL_CHARS", d.max_tool_chars)),
            s2_api_key=os.getenv("S2_API_KEY") or None,
            tool_cache_path=os.getenv("TOOL_CACHE") or None,
            tool_cache_mode=os.getenv("TOOL_CACHE_MODE", d.tool_cache_mode),
            verify=os.getenv("VERIFY", "0") == "1",
        )
