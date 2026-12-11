from functools import lru_cache

import openai
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent import make_client, run_agent
from .config import Settings
from .logging_setup import setup_logging
from .recorder import make_tool_runner

setup_logging()
app = FastAPI(title="paper-agent")


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()


@lru_cache
def get_tool_runner():
    return make_tool_runner(get_settings())


@lru_cache
def get_client():
    return make_client(get_settings())


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(
    req: AskRequest,
    settings: Settings = Depends(get_settings),
    client=Depends(get_client),
    tool_runner=Depends(get_tool_runner),
) -> dict:
    try:
        return run_agent(req.question, client=client, settings=settings, tool_runner=tool_runner).to_dict()
    except openai.APIError as e:
        raise HTTPException(status_code=502, detail=f"LLM backend error: {type(e).__name__}")
