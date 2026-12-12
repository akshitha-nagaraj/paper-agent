from types import SimpleNamespace

import pytest

from app.config import Settings


class FakeCompletions:
    """Stands in for client.chat.completions: replays scripted responses and records each call."""

    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.scripted.pop(0)


class FakeClient:
    def __init__(self, scripted):
        self.chat = SimpleNamespace(completions=FakeCompletions(scripted))

    @property
    def calls(self):
        return self.chat.completions.calls


def answer(text, prompt=10, completion=5):
    msg = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
    )


def tool_call(name, arguments, call_id="call_1", prompt=10, completion=5):
    tc = SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))
    msg = SimpleNamespace(content=None, tool_calls=[tc])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
    )


@pytest.fixture
def settings():
    return Settings(max_steps=3, llm_model="test-model", verify=False)


ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2309.06180v2</id>
    <published>2023-09-12T17:20:00Z</published>
    <title>Efficient Memory Management for Large Language Model
      Serving with PagedAttention</title>
    <summary>High throughput serving of large language models requires batching
      sufficiently many requests at a time.</summary>
    <author><name>Woosuk Kwon</name></author>
    <author><name>Zhuohan Li</name></author>
  </entry>
</feed>
"""

EMPTY_ATOM = '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'


@pytest.fixture(autouse=True)
def no_arxiv_wait(monkeypatch):
    """Real request spacing and retry waits would only slow the mocked tests down."""
    from app import tools

    monkeypatch.setattr(tools, "ARXIV_MIN_INTERVAL_S", 0.0)
    monkeypatch.setattr(tools, "S2_MIN_INTERVAL_S", 0.0)
    monkeypatch.setattr(tools, "S2_MIN_INTERVAL_NO_KEY_S", 0.0)
    monkeypatch.setattr(tools, "_retry_sleep", lambda s: None)
