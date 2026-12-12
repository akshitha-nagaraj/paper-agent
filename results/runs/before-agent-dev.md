### before-agent-dev
model `qwen2.5:7b-instruct` at `http://localhost:11434/v1`, concurrency 1, max_steps 6

tool cache: record, 9 hits, 0 misses, 21 live calls

| metric | value |
|---|---|
| questions (errors) | 25 (0) |
| retrieval hits (answerable) | 9/20 (0.45) |
| citation hits (answerable) | 8/20 (0.4) |
| tool retries / failed tool calls | 13 / 4 |
| citations found in tool results | 1.0 |
| answers citing an ID no tool returned | 0 |
| mean steps / tool calls | 2.2 / 1.2 |
| latency p50 / p95 (s) | 11.876 / 40.9 |
| prompt / completion tokens | 43963 / 4670 |
| hit step budget | 0 |
| wall time (s) | 427.28 |
