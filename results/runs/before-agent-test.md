### before-agent-test
model `qwen2.5:7b-instruct` at `http://localhost:11434/v1`, concurrency 1, max_steps 6

tool cache: record, 0 hits, 0 misses, 23 live calls

| metric | value |
|---|---|
| questions (errors) | 20 (0) |
| retrieval hits (answerable) | 6/15 (0.4) |
| citation hits (answerable) | 6/15 (0.4) |
| tool retries / failed tool calls | 9 / 3 |
| citations found in tool results | 0.96 |
| answers citing an ID no tool returned | 1 |
| mean steps / tool calls | 2.15 / 1.15 |
| latency p50 / p95 (s) | 13.759 / 37.156 |
| prompt / completion tokens | 33193 / 3548 |
| hit step budget | 0 |
| wall time (s) | 327.0 |
