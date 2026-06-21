#!/usr/bin/env bash
#
# minimax-m2.7-gb10.sh
# Known-good launch config for nvidia/MiniMax-M2.7-NVFP4 on a dual DGX Spark (GB10) cluster.
# Proven working: reasoning + tool calling + 131K context, ~25 tok/s, stable.
#
# Usage (from ~/spark-vllm-docker):
#   ./minimax-m2.7-gb10.sh
#
# Notes baked in from hard-won debugging:
#   - HF_HUB_DISABLE_XET=1  : avoids the Xet download path (had a truncated-shard issue)
#   - VLLM_RPC_TIMEOUT      : long timeout so a slow first cross-node decode doesn't get killed
#   - --enforce-eager       : CUDA graphs deadlock on MiniMax MoE across nodes on GB10
#   - --moe-backend flashinfer_cutlass : replaces deprecated VLLM_USE_FLASHINFER_MOE_FP4 env var
#   - tool-call + reasoning parsers     : required for OpenCode / agentic use and clean <think> rendering

set -euo pipefail

# Free reclaimable page cache on BOTH nodes before launch (maximize headroom near the mem ceiling).
echo "Flushing caches on both nodes..."
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' || true
ssh <ipname> 'sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"' || true

HF_HUB_DISABLE_XET=1 ./launch-cluster.sh \
  -e VLLM_NVFP4_GEMM_BACKEND=flashinfer-cutlass \
  -e SAFETENSORS_FAST_GPU=1 \
  -e OMP_NUM_THREADS=8 \
  -e VLLM_RPC_TIMEOUT=1800000 \
  exec vllm serve nvidia/MiniMax-M2.7-NVFP4 \
    --host 0.0.0.0 --port 30000 \
    --served-model-name minimax-m2.7 \
    --tensor-parallel-size 2 \
    --distributed-executor-backend ray \
    --quantization modelopt_fp4 \
    --moe-backend flashinfer_cutlass \
    --gpu-memory-utilization 0.85 \
    --max-model-len 131072 \
    --kv-cache-dtype fp8_e4m3 \
    --attention-backend flashinfer \
    --enforce-eager \
    --max-num-seqs 8 \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --enable-auto-tool-choice --tool-call-parser minimax_m2 \
    --reasoning-parser minimax_m2
