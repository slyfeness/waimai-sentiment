#!/bin/bash
set -euo pipefail
P=/persist_data/home/weiyu/lanyi/projects/waimai_sentiment
for f in s02_quality.py s03_build_splits.py s04_analysis.py; do
    bash "$P/scripts/cpu.sbatch" "$f"
done
