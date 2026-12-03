# Serve Qwen / Llama with vLLM on a rented GPU (OpenAI-compatible)

Pick a card that actually fits your model, start a vLLM server with an API key, and call it from the OpenAI SDK — with a small VRAM/KV-cache calculator so you size the GPU *before* you pay for it.

Works on any Linux machine with an NVIDIA GPU. If you need one, CloudGPU rents single GPUs by the minute or hour depending on the configuration ([LLM inference GPUs](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=github&utm_medium=github&utm_campaign=v4), [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4), [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4), availability on [/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).

> Maintained by the CloudGPU team. Issues and PRs welcome.

> **Interactive VRAM Sizing:** Want to check weights, KV cache (FP16/FP8), and GPU fit across 100 models before renting? Use the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (per-model pages e.g. [Qwen3 32B](https://cloudgpu.app/vram/qwen3-32b?utm_source=github&utm_medium=github&utm_campaign=v4), [Llama 3.3 70B](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=github&utm_medium=github&utm_campaign=v4), [DeepSeek R1](https://cloudgpu.app/vram/deepseek-r1?utm_source=github&utm_medium=github&utm_campaign=v4)).

## Files

| File | Purpose |
|---|---|
| `vram_estimate.py` | Weights + KV-cache estimate for a model on a given card; presets for Qwen2.5 / Llama 3.1 / Mistral or read any model from Hugging Face (`--hf`). No dependencies. |
| `serve.sh` | `vllm serve` with host, port, `--max-model-len`, `--gpu-memory-utilization`, tensor parallel and a required API key. |
| `client.py` | Streaming chat with the official `openai` SDK against your server. |
| `bench.py` | Quick N-parallel-requests check (p50/p95 latency, aggregate tokens/s) to compare settings on the same card. |
| `tests/` | Unit tests for the estimator (run in CI). |

## 1. Size the GPU first

```bash
python3 vram_estimate.py --preset qwen2.5-7b --vram 24 --context 8192
python3 vram_estimate.py --hf Qwen/Qwen2.5-14B-Instruct --vram 48 --context 16384
python3 vram_estimate.py --preset llama3.1-8b --vram 24 --kv-dtype fp8   # FP8 KV cache doubles capacity
```

How it works: `weights = params × bytes/param`, `KV per token = 2 × layers × kv_heads × head_dim × bytes`, and whatever is left of `VRAM × gpu_memory_utilization − weights − overhead` becomes KV cache. Output from the script (bf16 unless noted, `--gpu-memory-utilization 0.90`, 1.5 GB overhead):

| Model | Weights dtype | GPU | `--max-model-len` | Weights GB/GPU | KV cache tokens | Full-length seqs at once | Fits? |
|---|---|---|---|---|---|---|---|
| qwen2.5-7b | bf16 | 24 GB ×1 | 8192 | 14.19 | 110,599 | 13 | yes |
| qwen2.5-7b | bf16 | 32 GB ×1 | 32768 | 14.19 | 245,416 | 7 | yes |
| llama3.1-8b | bf16 | 24 GB ×1 | 8192 | 14.96 | 42,131 | 5 | yes |
| qwen2.5-14b | bf16 | 24 GB ×1 | 8192 | 27.38 | 0 | 0 | no |
| qwen2.5-14b | bf16 | 48 GB ×1 | 16384 | 27.38 | 78,201 | 4 | yes |
| qwen2.5-32b | AWQ (≈4-bit, approx.) | 48 GB ×1 | 8192 | 15.27 | 108,242 | 13 | yes |
| qwen2.5-32b | bf16 | 80 GB ×1 | 16384 | 61.09 | 38,523 | 2 | yes |
| qwen2.5-72b | bf16 | 80 GB ×1 | 8192 | 135.41 | 0 | 0 | no |
| qwen2.5-72b | bf16 | 80 GB ×2 (TP=2) | 8192 | 67.71 | 18,303 | 2 | yes |
| qwen2.5-72b | AWQ (approx.) | 48 GB ×1 | 8192 | 33.85 | 25,711 | 3 | yes |

Note how GQA matters: Qwen2.5-7B has 4 KV heads (56 KiB/token) while Llama-3.1-8B has 8 (128 KiB/token), so on the same 24 GB card Qwen holds about 2.6× more context. These are estimates — the authoritative number is the `GPU KV cache size: N tokens` line vLLM prints at start-up.

## 2. Start the server

```bash
pip install vllm            # on the GPU machine (a vLLM image/template already has it)
export VLLM_API_KEY=$(openssl rand -hex 24)
bash serve.sh                                         # Qwen/Qwen2.5-7B-Instruct, 8k context
MODEL=Qwen/Qwen2.5-14B-Instruct MAX_LEN=16384 bash serve.sh
MODEL=Qwen/Qwen2.5-72B-Instruct TP=2 bash serve.sh    # two GPUs
EXTRA_ARGS="--kv-cache-dtype fp8" bash serve.sh
```

Always set `--api-key` when the port is reachable from the internet; vLLM has no auth otherwise.

## 3. Call it

```bash
pip install openai
export VLLM_BASE_URL=http://127.0.0.1:8000/v1   # or https://<your-endpoint>/v1
python3 client.py "Explain the KV cache in two sentences."
python3 bench.py --concurrency 16 --requests 64
```

Any OpenAI-compatible tool (LangChain, LlamaIndex, Open WebUI, Continue, Cline …) works with the same base URL + key.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ValueError: ... max seq len ... larger than the maximum number of tokens that can be stored in KV cache` | Lower `MAX_LEN`, raise `GPU_UTIL` to 0.95, use `--kv-cache-dtype fp8`, or a bigger card (run the estimator). |
| `torch.OutOfMemoryError` during start-up / CUDA graph capture | Lower `GPU_UTIL` slightly or add `EXTRA_ARGS="--enforce-eager"`; make sure nothing else holds VRAM (`nvidia-smi`). |
| Model download is slow or gated | `export HF_TOKEN=...` (gated models) and keep `~/.cache/huggingface` on persistent storage between runs. |
| `401 Unauthorized` from the client | `VLLM_API_KEY` on the client must equal the server's. |

## Prefer not to run a server?

If you only need tokens, not your own deployment, CloudGPU also has an [OpenAI-compatible model API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (`https://cloudgpu.app/v1`) on the same balance as GPU rentals.

## License

MIT. Model weights keep their own licences.
