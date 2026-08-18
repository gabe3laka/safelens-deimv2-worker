# deploy/cosmos/Dockerfile -- SEPARATE RunPod endpoint serving
# nvidia/Cosmos-Reason2-8B via vLLM's OpenAI-compatible API.
#
# This image is NOT the vision worker. The vision worker talks to it over HTTP
# only (risk/cosmos_reasoner.py, REASONER_MODE=cosmos) -- no vLLM, transformers,
# or Cosmos weights ever enter the vision image, so YOLO26 VRAM and cold starts
# are untouched. See docs/cosmos-runbook.md for RunPod setup, env vars on the
# vision worker, quantization guidance, rollback, and the benchmark procedure.
#
# Build:  docker build -t <registry>/safelens-cosmos-reason:v1 deploy/cosmos
# Run  :  needs a GPU (>=32 GB VRAM for bf16; FP8 fits ~half of that -- see the
#         runbook's quantization warning before using ANY quantized deployment)
#         and the RunPod network volume mounted at /runpod-volume so the ~17 GB
#         of weights persist across cold starts.

# Pin the vLLM release; bump deliberately after re-running the benchmark.
FROM vllm/vllm-openai:v0.11.0

# Hugging Face cache on the network volume: weights download once, cold starts
# reuse them instead of re-pulling ~17 GB.
ENV HF_HOME=/runpod-volume/.cache/huggingface

# Serving knobs (override per deployment; defaults match docs/cosmos-runbook.md).
# COSMOS_SERVED_NAME must equal the vision worker's COSMOS_MODEL (default
# nvidia/Cosmos-Reason2-8B) -- it is the "model" field the worker sends.
ENV COSMOS_MODEL_REPO="nvidia/Cosmos-Reason2-8B"
ENV COSMOS_SERVED_NAME="nvidia/Cosmos-Reason2-8B"
# 8192-16384 is the model's recommended window; 8192 is plenty for one image +
# the box-decision prompt and keeps the KV cache small.
ENV COSMOS_MAX_MODEL_LEN="8192"
ENV COSMOS_GPU_MEM_UTIL="0.85"
# Extra args slot, e.g. "--quantization fp8" (see the runbook FIRST) or
# "--api-key $VLLM_API_KEY" to require the worker's COSMOS_API_KEY.
ENV COSMOS_EXTRA_ARGS=""

EXPOSE 8000

# --reasoning-parser qwen3: Cosmos-Reason2 is Qwen3-VL-based and emits a
# chain-of-thought; the parser strips it server-side so message.content is the
# final (JSON) answer the worker parses. --enable-prefix-caching reuses the
# shared system+prompt prefix across requests.
ENTRYPOINT vllm serve "$COSMOS_MODEL_REPO" \
    --served-model-name "$COSMOS_SERVED_NAME" \
    --host 0.0.0.0 --port 8000 \
    --max-model-len "$COSMOS_MAX_MODEL_LEN" \
    --gpu-memory-utilization "$COSMOS_GPU_MEM_UTIL" \
    --reasoning-parser qwen3 \
    --enable-prefix-caching \
    $COSMOS_EXTRA_ARGS
