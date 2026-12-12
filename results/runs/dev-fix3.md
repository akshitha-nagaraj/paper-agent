### dev-fix3
model `qwen2.5:7b-instruct` at `http://localhost:11434/v1`, concurrency 1, max_steps 6

tool cache: record, 15 hits, 0 misses, 25 live calls

| metric | value |
|---|---|
| questions (errors) | 25 (0) |
| retrieval hits (answerable) | 6/20 (0.3) |
| citation hits (answerable) | 5/20 (0.25) |
| tool retries / failed tool calls | 0 / 0 |
| answers sent back by the check (total rejections) | 15 (25) |
| citations found in tool results | 0.885 |
| answers citing an ID no tool returned | 2 |
| mean steps / tool calls | 3.2 / 1.6 |
| latency p50 / p95 (s) | 17.424 / 28.284 |
| prompt / completion tokens | 80070 / 6395 |
| hit step budget | 0 |
| wall time (s) | 423.64 |
