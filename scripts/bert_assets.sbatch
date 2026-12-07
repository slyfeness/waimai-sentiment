#!/bin/bash
set -euo pipefail
umask 077
F=/file_storage01/home/weiyu/lanyi/projects/waimai_sentiment
E=/file_storage01/home/weiyu/lanyi/envs/waimai
cd "$F"
source scripts/direct_http.sh
export HF_HOME="$F/cache/huggingface" HF_HUB_ETAG_TIMEOUT=12 HF_HUB_DOWNLOAD_TIMEOUT=35
for endpoint in https://hf-mirror.com https://huggingface.co; do
    if ! direct_probe "$endpoint/api/models/hfl/chinese-roberta-wwm-ext"; then continue; fi
    if HF_ENDPOINT="$endpoint" "$E/bin/python" -u - <<'PY'
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
repo="hfl/chinese-roberta-wwm-ext"
info=HfApi().model_info(repo, timeout=20)
files={x.rfilename for x in info.siblings}
weight="model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
assert weight in files, files
p=Path(snapshot_download(repo, revision=info.sha, allow_patterns=[weight,"config.json","vocab.txt","tokenizer.json","tokenizer_config.json","special_tokens_map.json"], local_dir="models/bert_source", max_workers=4))
from transformers import AutoModelForSequenceClassification
model=AutoModelForSequenceClassification.from_pretrained(p,num_labels=2,local_files_only=True)
print(model.__class__.__name__,weight,info.sha)
Path("results/logs/bert_asset.json").write_text(json.dumps({"repo":repo,"revision":info.sha,"weights_file":weight,"bytes":(p/weight).stat().st_size,"class":model.__class__.__name__,"endpoint":HfApi().endpoint},indent=2))
PY
    then exit 0; fi
done
exit 1
