# Built-in latency metrics

Every model call Fortis makes is timed, counted and stored, so performance questions ("is the GPU build faster?",
"what did the bigger context window cost?") are answered with measurements from the running program.

## Where you see it

* **Under every chat reply:** `first token 0.8 s · 12.4 s total · 316 tokens · 25 tok/s`.
* **Reports:** the reply says `Generated in 42.1 s (7 model calls, 31.2 tok/s)`.
* **Triage notes:** `total time: 0.04 s (deterministic, no model call)` or `... (includes the model step)`.
* **Model dialog -> Performance:** calls, errors, median, p95, first-token time and generation speed per kind, the
  active model/backend/GPU layers/context, **Download CSV** and **Reset**.
* **API:** `GET /metrics/latency?kind=&limit=&last=`, `GET /metrics/latency.csv`, `POST /metrics/reset`.
* **Benchmark:** `python scripts/bench_latency.py --label vulkan-all-layers` (repeatable, warm-up excluded).

## Definitions

| Field | Meaning |
|---|---|
| `total_s` | wall time of the call |
| `queue_s` | time before generation could start: model load + waiting for the model |
| `gen_s` | time from getting the model to the last token |
| `ttft_s` | time to the first token the model produced (prompt processing speed) |
| `first_visible_s` | time to the first token the *user* could see (later than `ttft_s` for reasoning models) |
| `decode_tps` | tokens per second after the first token (streaming) |
| `tps` | completion tokens / `gen_s`, includes prompt processing (every call) |
| `prefill_tps` | prompt tokens / `ttft_s` |
| kinds | `stream` (chat), `chat`, `json` (analysis calls), `report` and `triage` (whole runs, aggregated) |

Token counts come from the backend when it reports them, from the tokenizer otherwise. Samples are kept in memory
(last 1000) and appended to `<data dir>/metrics/latency.jsonl` (rotated at 2 MB), so they survive restarts.

## Comparing configurations for a report

1. Start Fortis with `FORTIS_N_GPU_LAYERS=0`, run `python scripts/bench_latency.py --label cpu --json cpu.json`.
2. Repeat with `FORTIS_N_GPU_LAYERS=999` (`--label gpu`), and with different `FORTIS_N_CTX` values if relevant.
3. Quote time to first token and generation speed (mean +- std dev) per prompt size, plus the CSV from normal use.

## Failure diagnostics

If the analysis model keeps returning unusable output, the error now names the reason and
`<data dir>/diagnostics/last_failure.json` records every attempt (sampling settings, grammar on/off, reason, an
excerpt of the output). Prompts are not stored.
