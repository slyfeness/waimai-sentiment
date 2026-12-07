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
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
declare -a gpus
IFS=',' read -r -a gpus <<<"${CUDA_VISIBLE_DEVICES:?}"
mapfile -t qualifying < <("$E/bin/python" -c 'import json; print(*[x["index"] for x in json.load(open("results/logs/env_hardware.json"))["cards"] if x["available"]],sep="\n")')
mapfile -t seeds < <("$E/bin/python" -c 'import yaml; print(*yaml.safe_load(open("configs/config.yaml"))["bert_seeds"],sep="\n")')
test "${#gpus[@]}" -ge "${#qualifying[@]}"
test -s results/logs/bert_asset.json
printf 'RESIDENT STEP %s.%s; visible devices %s\n' "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$CUDA_VISIBLE_DEVICES"
job_dir="results/logs/bert-queue-$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir "$job_dir"
exec 8>"$job_dir/queue.lock"
printf '0\n' > "$job_dir/index"
run_one() {
    local gpu="$1" version="$2" seed="$3" id="bert_${2}_s${3}"
    if [[ -s "results/logs/$id.json" && -s "results/preds/$id.csv" ]]; then return 0; fi
    local attempt
    for attempt in 1 2; do
        if CUDA_VISIBLE_DEVICES="$gpu" "$E/bin/python" -u src/s06_train_bert.py --train_version "$version" --seed "$seed" >"$job_dir/$id.attempt-$attempt.log" 2>&1; then
            cp "$job_dir/$id.attempt-$attempt.log" "results/logs/$id.log"
            return 0
        fi
    done
    cp "$job_dir/$id.attempt-2.log" "results/logs/$id.log"
    return 1
}
run_one "${gpus[${qualifying[0]}]}" v3 "${seeds[0]}"
printf 'SMOKE_OK v3 seed=%s\n' "${seeds[0]}"
tasks=()
for version in v3 v2 v1 v0; do
    for seed in "${seeds[@]}"; do
        if [[ "$version" != v3 || "$seed" != "${seeds[0]}" ]]; then tasks+=("$version $seed"); fi
    done
done
worker() {
    local gpu="$1" slot version seed
    exec 7>"$job_dir/queue.lock"
    while true; do
        flock 7
        read -r slot < "$job_dir/index"
        if ((slot >= ${#tasks[@]})); then flock -u 7; return 0; fi
        printf '%s\n' "$((slot+1))" > "$job_dir/index"
        flock -u 7
        read -r version seed <<<"${tasks[$slot]}"
        if run_one "$gpu" "$version" "$seed"; then
            printf 'COMPLETE %s %s gpu=%s\n' "$version" "$seed" "$gpu"
        else
            printf 'FAILED %s %s gpu=%s\n' "$version" "$seed" "$gpu"
        fi
    done
}
pids=()
for logical in "${qualifying[@]}"; do worker "${gpus[$logical]}" & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
printf 'BERT_QUEUE_DONE\n'
