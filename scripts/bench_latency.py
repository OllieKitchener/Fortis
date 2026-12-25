#!/usr/bin/env python3
"""Repeatable latency benchmark for the loaded local model.

    python scripts/bench_latency.py                      # 5 runs of a short and a long prompt
    python scripts/bench_latency.py --runs 10 --label vulkan-all-layers --json out.json

Run it once per configuration you want to compare (FORTIS_N_GPU_LAYERS=0 for CPU, 999 for the GPU, different
FORTIS_N_CTX ...), with a different --label each time. It reports time to first token (prompt processing),
generation speed (tokens/s) and total time, using the same measurements Fortis records during normal use.
The first run per prompt is a warm-up and is excluded.
"""
import argparse
import asyncio
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import metrics  # noqa: E402

SHORT = "In two sentences, explain why multi-factor authentication matters for administrator accounts."
LONG_CONTEXT = ("The organisation runs a flat network. Domain admins share one password. Backups are stored on the same "
                "domain-joined file server and are never tested. Remote access uses RDP exposed to the internet. ") * 25
LONG = LONG_CONTEXT + "\nList the five most urgent risks above and one fix for each."


async def one(chat_stream, prompt: str) -> None:
    async for _ in chat_stream([{"role": "user", "content": prompt}], temperature=0.2):
        pass


async def bench(runs: int, label: str) -> dict:
    from engine import chat_stream
    results = {}
    for name, prompt in (("short prompt", SHORT), ("long prompt (~1.5k tokens)", LONG)):
        await one(chat_stream, prompt)                                      # warm-up (load, caches)
        metrics.recorder.reset()
        for _ in range(runs):
            await one(chat_stream, prompt)
        samples = [s for s in metrics.recorder.recent(runs, "stream") if s.ok]
        def col(attr):
            vals = [getattr(s, attr) for s in samples if getattr(s, attr) is not None]
            return (round(statistics.mean(vals), 3), round(statistics.pstdev(vals), 3)) if vals else (None, None)
        results[name] = {"runs": len(samples), "prompt_tokens": samples[-1].prompt_tokens if samples else 0,
                         "ttft_s": col("ttft_s"), "decode_tps": col("decode_tps"), "total_s": col("total_s"),
                         "completion_tokens": col("completion_tokens")[0], "config": samples[-1].__dict__ if samples else {}}
    return {"label": label, "results": results}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--label", default="default")
    ap.add_argument("--json")
    args = ap.parse_args()
    out = asyncio.run(bench(args.runs, args.label))
    print(f"\nLatency benchmark '{out['label']}' ({args.runs} measured runs per prompt, mean +- std dev)")
    for name, r in out["results"].items():
        cfg = r["config"]
        print(f"\n{name}: {r['prompt_tokens']} prompt tokens, ~{r['completion_tokens']} generated")
        print(f"  time to first token  {r['ttft_s'][0]} s +- {r['ttft_s'][1]}")
        print(f"  generation speed     {r['decode_tps'][0]} tok/s +- {r['decode_tps'][1]}")
        print(f"  total                {r['total_s'][0]} s +- {r['total_s'][1]}")
        if cfg:
            print(f"  config: {cfg.get('model')} | {cfg.get('backend')} | {cfg.get('n_gpu_layers')} GPU layers | context {cfg.get('n_ctx')}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
