#!/bin/bash
set -euo pipefail
umask 077
export WAIMAI_ROOT=/file_storage01/home/weiyu/lanyi/projects/waimai_sentiment
E=/file_storage01/home/weiyu/lanyi/envs/waimai
cd "$WAIMAI_ROOT"
source scripts/direct_http.sh
export HF_HOME="$WAIMAI_ROOT/cache/huggingface" HF_DATASETS_CACHE="$WAIMAI_ROOT/cache/huggingface/datasets"
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_ETAG_TIMEOUT=10 HF_HUB_DOWNLOAD_TIMEOUT=20
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="$WAIMAI_ROOT/cache/matplotlib" PYTHONDONTWRITEBYTECODE=1
[[ $# -gt 0 ]]
case "$1" in
    01)
        for ep in https://hf-mirror.com https://huggingface.co; do
            if direct_probe "$ep/api/models/hfl/chinese-roberta-wwm-ext" && HF_ENDPOINT="$ep" "$E/bin/python" -c 'from huggingface_hub import snapshot_download; print(snapshot_download("hfl/chinese-roberta-wwm-ext", allow_patterns=["config.json","vocab.txt","tokenizer.json","tokenizer_config.json","special_tokens_map.json"], local_dir="models/bert_source", max_workers=4))'; then
                break
            fi
        done
        test -s models/bert_source/vocab.txt
        export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
        exec "$E/bin/python" -u src/s01_load_explore.py
        ;;
    *) exec "$E/bin/python" -u "src/$1" "${@:2}" ;;
esac
