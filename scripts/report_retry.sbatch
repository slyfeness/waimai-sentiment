#!/bin/bash
set -euo pipefail
P=/persist_data/home/weiyu/lanyi/projects/waimai_sentiment
bash "$P/scripts/cpu.sbatch" s02_quality.py
bash "$P/scripts/cpu.sbatch" build_report.py
bash "$P/scripts/cpu.sbatch" verify_delivery.py
