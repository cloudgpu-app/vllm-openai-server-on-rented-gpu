#!/usr/bin/env bash
# Start an OpenAI-compatible vLLM server. Override any variable on the command line:
#   MODEL=Qwen/Qwen2.5-14B-Instruct MAX_LEN=16384 bash serve.sh
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-8192}"
GPU_UTIL="${GPU_UTIL:-0.90}"
TP="${TP:-1}"
: "${VLLM_API_KEY:?set VLLM_API_KEY to a long random string, e.g. export VLLM_API_KEY=\$(openssl rand -hex 24)}"

exec vllm serve "$MODEL" \
  --host 0.0.0.0 --port "$PORT" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --tensor-parallel-size "$TP" \
  --api-key "$VLLM_API_KEY" \
  ${EXTRA_ARGS:-}
