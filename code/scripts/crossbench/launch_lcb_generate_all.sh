#!/bin/bash
# Launch all 6 LiveCodeBench generations in parallel (one GPU each), wait for all.
# RC_GPU0 = index of the first GPU to use; the 6 jobs take RC_GPU0 .. RC_GPU0+5.
# RC_SCRATCH = scratch dir for logs and the torch.compile cache.
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}
export VLLM_USE_MODELSCOPE=False
export VLLM_LOGGING_LEVEL=WARNING
cd "$(cd "$(dirname "$0")/../.." && pwd)" || exit 9
SCRATCH=${RC_SCRATCH:-$PWD/.rc_scratch}
export TMPDIR=$SCRATCH/tmp
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH/tmp/ti
mkdir -p "$SCRATCH/logs" "$SCRATCH/tmp/ti"
gpu=${RC_GPU0:-0}
for m in deepseek-coder-6.7b-instruct CodeLlama-13b-Instruct-hf starcoder2-15b-instruct-v0.1 Qwen2.5-Coder-7B-Instruct Llama-3.1-8B-Instruct DeepSeek-Coder-V2-Lite-Instruct; do
  CUDA_VISIBLE_DEVICES=$gpu python scripts/crossbench/run_lcb_generate.py "$m" > "$SCRATCH/logs/gen_$m.log" 2>&1 &
  echo "launched $m on GPU $gpu pid $!"
  gpu=$((gpu+1))
done
wait
echo "ALL_GENERATIONS_DONE parquets=$(ls rankcert/data_store/lcb/gen/*.parquet 2>/dev/null | wc -l)"
