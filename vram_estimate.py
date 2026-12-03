#!/usr/bin/env python3
"""Estimate whether a model fits a GPU under vLLM, and how many concurrent
sequences the remaining VRAM can hold as KV cache.

    python3 vram_estimate.py --preset qwen2.5-7b --vram 24 --context 8192
    python3 vram_estimate.py --hf Qwen/Qwen2.5-14B-Instruct --vram 80 --dtype bf16
    python3 vram_estimate.py --preset llama3.1-8b --vram 24 --kv-dtype fp8

The numbers are estimates: weights + KV cache + a fixed overhead for
activations / CUDA graphs. Always confirm with the real server log line
"GPU KV cache size: N tokens" that vLLM prints at start-up.
"""
import argparse
import json
import sys
import urllib.request

BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "awq": 0.5, "gptq": 0.5, "int4": 0.5}

# params (billions), layers, kv heads, head dim  -- from each model's config.json
PRESETS = {
    "qwen2.5-0.5b": (0.494, 24, 2, 64),
    "qwen2.5-1.5b": (1.54, 28, 2, 128),
    "qwen2.5-3b": (3.09, 36, 2, 128),
    "qwen2.5-7b": (7.62, 28, 4, 128),
    "qwen2.5-14b": (14.7, 48, 8, 128),
    "qwen2.5-32b": (32.8, 64, 8, 128),
    "qwen2.5-72b": (72.7, 80, 8, 128),
    "llama3.1-8b": (8.03, 32, 8, 128),
    "llama3.1-70b": (70.6, 80, 8, 128),
    "mistral-7b": (7.25, 32, 8, 128),
}

GIB = 1024 ** 3


def from_hf(model_id, timeout=20):
    """Read layer/head shapes from config.json and the parameter count from
    the Hugging Face model API (safetensors metadata)."""
    base = f"https://huggingface.co/{model_id}"
    with urllib.request.urlopen(f"{base}/resolve/main/config.json", timeout=timeout) as r:
        cfg = json.loads(r.read())
    cfg = cfg.get("text_config", cfg)
    layers = cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    kv = cfg.get("num_key_value_heads", heads)
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{model_id}", timeout=timeout) as r:
        meta = json.loads(r.read())
    total = (meta.get("safetensors") or {}).get("total")
    if not total:
        raise SystemExit("model API has no safetensors parameter count; pass --params")
    return total / 1e9, layers, kv, head_dim


def estimate(params_b, layers, kv_heads, head_dim, vram_gb, context, dtype="bf16",
             kv_dtype=None, util=0.90, overhead_gb=1.5, tp=1):
    w_bytes = BYTES[dtype]
    kv_bytes = BYTES[kv_dtype or ("bf16" if dtype in ("awq", "gptq", "int4", "int8", "fp8") else dtype)]
    weights_gb = params_b * 1e9 * w_bytes / GIB / tp
    kv_per_token = 2 * layers * kv_heads * head_dim * kv_bytes / tp  # K and V
    budget_gb = vram_gb * util - weights_gb - overhead_gb
    kv_tokens = int(max(budget_gb, 0) * GIB / kv_per_token)
    return {
        "weights_gb_per_gpu": round(weights_gb, 2),
        "kv_cache_kib_per_token": round(kv_per_token / 1024, 1),
        "kv_budget_gb_per_gpu": round(budget_gb, 2),
        "kv_cache_tokens": kv_tokens,
        "full_context_sequences": kv_tokens // context if context else None,
        "fits": budget_gb > 0 and kv_tokens >= context,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--preset", choices=sorted(PRESETS))
    src.add_argument("--hf", help="Hugging Face model id, e.g. Qwen/Qwen2.5-7B-Instruct")
    src.add_argument("--shape", nargs=4, type=float, metavar=("PARAMS_B", "LAYERS", "KV_HEADS", "HEAD_DIM"))
    p.add_argument("--vram", type=float, required=True, help="VRAM per GPU in GB")
    p.add_argument("--context", type=int, default=8192, help="--max-model-len you plan to use")
    p.add_argument("--dtype", default="bf16", choices=sorted(BYTES))
    p.add_argument("--kv-dtype", choices=sorted(BYTES), help="KV cache dtype (vLLM --kv-cache-dtype)")
    p.add_argument("--util", type=float, default=0.90, help="vLLM --gpu-memory-utilization")
    p.add_argument("--overhead", type=float, default=1.5, help="GB reserved for activations/CUDA graphs")
    p.add_argument("--tp", type=int, default=1, help="tensor parallel size (number of GPUs)")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    if a.preset:
        shape = PRESETS[a.preset]
    elif a.hf:
        shape = from_hf(a.hf)
    else:
        shape = (a.shape[0], int(a.shape[1]), int(a.shape[2]), int(a.shape[3]))
    r = estimate(*shape, vram_gb=a.vram, context=a.context, dtype=a.dtype, kv_dtype=a.kv_dtype,
                 util=a.util, overhead_gb=a.overhead, tp=a.tp)
    if a.json:
        print(json.dumps(r, indent=2))
    else:
        print(f"weights per GPU      : {r['weights_gb_per_gpu']} GB")
        print(f"KV cache per token   : {r['kv_cache_kib_per_token']} KiB")
        print(f"KV budget per GPU    : {r['kv_budget_gb_per_gpu']} GB")
        print(f"KV cache capacity    : {r['kv_cache_tokens']:,} tokens")
        print(f"full {a.context}-token sequences at once: {r['full_context_sequences']}")
        print("verdict              :", "fits" if r["fits"] else
              "does NOT fit - lower --context, quantize, use --kv-dtype fp8, or add GPUs (--tp)")
    return 0 if r["fits"] else 2


if __name__ == "__main__":
    sys.exit(main())
