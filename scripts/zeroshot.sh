#!/bin/bash
set -euo pipefail
umask 077
export WAIMAI_ROOT=/file_storage01/home/weiyu/lanyi/projects/waimai_sentiment
E=/file_storage01/home/weiyu/lanyi/envs/waimai
R=/file_storage01/home/weiyu/lanyi/reports/SHARED_GPU_RESIDENT
cd "$WAIMAI_ROOT"
exec 9<>"$R/WORKLOAD_$SLURM_JOB_ID.lock"
flock -n 9
source scripts/direct_http.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
printf 'RESIDENT STEP %s.%s; CUDA_VISIBLE_DEVICES=%s\n' "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$CUDA_VISIBLE_DEVICES"
exec "$E/bin/python" -u src/s08_zeroshot_llm.py "$@"
