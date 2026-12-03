#!/usr/bin/env python3
"""Tiny concurrency check: N parallel chat requests, report latency and tokens/s.

    python3 bench.py --concurrency 16 --requests 64 --max-tokens 256

Use it to compare --max-model-len / --gpu-memory-utilization settings on the
same card, not as a formal benchmark (use `vllm bench serve` for that).
"""
import argparse
import asyncio
import os
import statistics
import time

from openai import AsyncOpenAI


async def one(client, model, max_tokens, sem, results):
    async with sem:
        t0 = time.perf_counter()
        r = await client.chat.completions.create(
            model=model, max_tokens=max_tokens, temperature=0.0,
            messages=[{"role": "user", "content": "Write a short story about a lighthouse keeper."}])
        results.append((time.perf_counter() - t0, r.usage.completion_tokens if r.usage else 0))


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=256)
    a = p.parse_args()
    client = AsyncOpenAI(base_url=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
                         api_key=os.environ["VLLM_API_KEY"])
    model = os.environ.get("MODEL") or (await client.models.list()).data[0].id
    sem = asyncio.Semaphore(a.concurrency)
    results = []
    t0 = time.perf_counter()
    await asyncio.gather(*(one(client, model, a.max_tokens, sem, results) for _ in range(a.requests)))
    wall = time.perf_counter() - t0
    lat = sorted(x[0] for x in results)
    toks = sum(x[1] for x in results)
    print(f"model {model}  requests {len(results)}  concurrency {a.concurrency}")
    print(f"latency p50 {statistics.median(lat):.2f}s  p95 {lat[int(len(lat) * 0.95) - 1]:.2f}s")
    print(f"output tokens {toks}  aggregate {toks / wall:.1f} tok/s  wall {wall:.1f}s")


if __name__ == "__main__":
    asyncio.run(main())
