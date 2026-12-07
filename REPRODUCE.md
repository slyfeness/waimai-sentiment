# 中文外卖评论情感分类 · waimai_10k

项目根目录为 `/file_storage01/home/weiyu/lanyi/projects/waimai_sentiment`。源码和轻量 Slurm 脚本在小盘真实项目目录，经项目根目录的 `src/`、`scripts/`、`configs/` 链接访问。工作目录设为项目根目录。固定的训练和评测配置位于 `configs/config.yaml`。

## 祝融复现

以当前持有且空闲的四卡 Slurm 分配号替换 `JOB_ID`。各 CPU 作业须成功完成后再使用其产物。四卡分配依祝融的 gre / professors 常驻方式申请，GPU 型号以第 0 步实测为准。外部下载先核验直连；Hugging Face 资产优先用 hf-mirror.com。已有项目缓存和当前本地 9B 权重可复用。

| 环节 | 命令 |
|---|---|
| 0 环境依赖 | `sbatch -p gre -A professors -c 3 --mem=12G --output=results/logs/prepare-%j.log scripts/prepare_env.sbatch` |
| 0 字体备选 | `sbatch -p gre -A professors -c 2 --mem=4G --output=results/logs/font-%j.log scripts/font_fallback.sbatch`（需要时执行） |
| 0 GPU 和数据入口 | `srun --jobid=JOB_ID --overlap --exact -N1 -n1 -c4 --gres=gpu:4 bash scripts/env_check.sh` |
| 1 数据和长度 | `sbatch -p gre -A professors -c 6 --mem=12G --output=results/logs/01-%j.log scripts/cpu.sbatch 01` |
| 2 质量、3 切分、4 分析 | `sbatch -p gre -A professors -c 6 --mem=16G --output=results/logs/02-04-%j.log scripts/quality_analysis.sbatch` |
| BERT 权重 | `sbatch -p gre -A professors -c 6 --mem=14G --output=results/logs/bert-assets-%j.log scripts/bert_assets.sbatch` |
| 5 基线和 5b Cleanlab | `sbatch -p gre -A professors -c 8 --mem=16G --output=results/logs/05-%j.log scripts/baseline.sbatch` |
| 5b 逐条审阅合并 | `sbatch -p gre -A professors -c 3 --mem=8G scripts/cpu.sbatch merge_cleanlab_review.py` |
| 6 BERT 冒烟和四卡队列 | `srun --jobid=JOB_ID --overlap --exact -N1 -n1 -c24 --gres=gpu:4 bash scripts/run_bert_all.sh` |
| 8 零样本 | `srun --jobid=JOB_ID --overlap --exact -N1 -n1 -c6 --gres=gpu:1 bash scripts/zeroshot.sh` |
| 7 泄漏演示 | `sbatch -p gre -A professors -c 5 --mem=10G scripts/cpu.sbatch s10_leakage_demo.py` |
| 7 对比和最终评价 | `sbatch -p gre -A professors -c 4 --mem=12G scripts/cpu.sbatch s07_compare.py`（需要第 8 步的结果） |
| 9 误判提取 | `sbatch -p gre -A professors -c 3 --mem=8G scripts/cpu.sbatch s09_error_analysis.py --extract` |
| 9 逐条判断合并 | `sbatch -p gre -A professors -c 3 --mem=8G scripts/cpu.sbatch s09_error_analysis.py` |
| 10 生成报告 | `sbatch -p gre -A professors -c 3 --mem=8G scripts/cpu.sbatch build_report.py` |

数据校验以 `data/processed/split_manifest.json` 为准，测试集 MD5 不匹配会终止训练或后续评估。人工记录绑定实际 row_id 与排名，软硬件差异导致排名或预测改变时必须重审对应行。BERT 最佳 checkpoint 和预测保存到项目目录，训练和推理解读见 `report/report.md`；作业、时间和过程见 `RUN_LOG.md`。
