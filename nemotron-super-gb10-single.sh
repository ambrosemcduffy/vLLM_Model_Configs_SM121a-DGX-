#!/usr/bin/env bash
set -euo pipefail

echo "Flushing page cache..."
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' || true

HF_HUB_DISABLE_XET=1 ./launch-cluster.sh \
  -e VLLM_NVFP4_GEMM_BACKEND=flashinfer-cutlass \
  -e SAFETENSORS_FAST_GPU=1 \
  -e OMP_NUM_THREADS=8 \
  exec vllm serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 \
    --served-model-name nemotron-3-super \
    --host 0.0.0.0 --port 30000 \
    --async-scheduling --dtype auto --trust-remote-code \
    --tensor-parallel-size 1 \
    --kv-cache-dtype fp8 --mamba-ssm-cache-dtype float16 \
    --max-model-len 131072 --gpu-memory-utilization 0.85 \
    --max-cudagraph-capture-size 128 --enable-chunked-prefill \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser nemotron_v3 \
    --override-generation-config '{"temperature": 1.0, "top_p": 0.95}'
