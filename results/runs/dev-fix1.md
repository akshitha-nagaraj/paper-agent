### dev-fix1
model `qwen2.5:7b-instruct` at `http://localhost:11434/v1`, concurrency 1, max_steps 6

tool cache: record, 12 hits, 0 misses, 58 live calls

| metric | value |
|---|---|
| questions (errors) | 25 (0) |
| retrieval hits (answerable) | 7/20 (0.35) |
| citation hits (answerable) | 5/20 (0.25) |
| tool retries / failed tool calls | 0 / 2 |
| answers sent back by the check (total rejections) | 21 (41) |
| citations found in tool results | 1.0 |
| answers citing an ID no tool returned | 0 |
| mean steps / tool calls | 5.52 / 2.88 |
| latency p50 / p95 (s) | 51.191 / 98.902 |
| prompt / completion tokens | 224467 / 15700 |
| hit step budget | 6 |
| wall time (s) | 1361.49 |
