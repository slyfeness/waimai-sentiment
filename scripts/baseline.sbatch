#!/bin/bash
set -euo pipefail
P=/persist_data/home/weiyu/lanyi/projects/waimai_sentiment
bash "$P/scripts/cpu.sbatch" s05_baseline_tfidf.py --versions v0 v1 v2
bash "$P/scripts/cpu.sbatch" s05b_cleanlab.py
bash "$P/scripts/cpu.sbatch" s05_baseline_tfidf.py --versions v3
