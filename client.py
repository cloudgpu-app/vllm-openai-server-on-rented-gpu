#!/usr/bin/env python3
"""Talk to the vLLM server with the official OpenAI Python SDK.

    export VLLM_BASE_URL=http://127.0.0.1:8000/v1   # or your HTTPS endpoint + /v1
    export VLLM_API_KEY=...                          # same value the server uses
    python3 client.py "Explain KV cache in two sentences."
"""
import os
import sys

from openai import OpenAI


def main():
    client = OpenAI(base_url=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
                    api_key=os.environ["VLLM_API_KEY"])
    model = os.environ.get("MODEL") or client.models.list().data[0].id
    prompt = " ".join(sys.argv[1:]) or "Say hello in five languages."
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=int(os.environ.get("MAX_TOKENS", "512")),
        temperature=0.7,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
