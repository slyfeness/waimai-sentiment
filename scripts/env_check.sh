#!/bin/bash
set -euo pipefail
umask 077
F=/file_storage01/home/weiyu/lanyi/projects/waimai_sentiment
E=/file_storage01/home/weiyu/lanyi/envs/waimai
R=/file_storage01/home/weiyu/lanyi/reports/SHARED_GPU_RESIDENT
cd "$F"
exec 9<>"$R/WORKLOAD_$SLURM_JOB_ID.lock"
flock -n 9
source "$F/scripts/direct_http.sh"
export HF_HOME="$F/cache/huggingface" HF_DATASETS_CACHE="$F/cache/huggingface/datasets"
export HF_HUB_ETAG_TIMEOUT=12 HF_HUB_DOWNLOAD_TIMEOUT=16
export MPLCONFIGDIR="$F/cache/matplotlib" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$MPLCONFIGDIR"
exec > >(tee "$F/results/logs/env.txt") 2>&1
date -u +'%Y-%m-%dT%H:%M:%SZ'
printf 'Slurm job.step: %s.%s on %s\n' "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$SLURMD_NODENAME"
"$E/bin/python" -u "$F/src/s00_env_check.py" hardware --output "$F/results/logs/env_hardware.json"
for endpoint in https://huggingface.co https://hf-mirror.com; do
  if direct_probe "$endpoint/api/datasets/XiangPan/waimai_10k"; then
    if HF_ENDPOINT="$endpoint" timeout 150 "$E/bin/python" -u "$F/src/s00_env_check.py" dataset; then
      printf '%s\n' "$endpoint" > "$F/results/logs/hf_endpoint.txt"
      echo 'STEP_0=PASS'
      exit 0
    fi
  fi
  printf 'Dataset load did not pass via %s\n' "$endpoint"
done
echo 'STEP_0=BLOCKED_HF_DIRECT'
exit 2
