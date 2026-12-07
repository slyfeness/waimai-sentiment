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

## 第 2 轮修订（复用已保存预测）

在祝融项目根目录按顺序运行下列 CPU 作业。BERT 和 Qwen 使用第 1 轮的冻结预测，Cleanlab 标记与 V3 训练集沿用第 1 轮 C=4 的产物，测试集和原参考标签保持原样。公开仓库的训练切分及预测不包含评论全文，在原服务器复算，或先以数据源和原切分清单重建等价的输入。

| 步骤 | 命令 |
| --- | --- |
| 核对第 1 轮参考区间 | `sbatch -p gre -A professors -c 2 --mem=8G scripts/cpu.sbatch s07_compare.py --check-round1`（需保留服务器 `revision2/round1/` 冻结预测） |
| 扩展 TF-IDF 网格 | `sbatch -p gre -A professors -c 4 --mem=12G scripts/cpu.sbatch s05_baseline_tfidf.py --versions v0 v1 v2 v3`（包括 V2_word；若选中 64 才加 256） |
| 三种子和清洗对比 | `sbatch -p gre -A professors -c 2 --mem=8G scripts/cpu.sbatch s07_compare.py` |
| 复核泄漏演示 | `sbatch -p gre -A professors -c 2 --mem=8G scripts/cpu.sbatch s10_leakage_demo.py` |
| 更新 TF-IDF 与 BERT 的错例对照 | `sbatch -p gre -A professors -c 2 --mem=8G scripts/cpu.sbatch s09_error_analysis.py` |
| 共同错例与标签质量 | `sbatch -p gre -A professors -c 2 --mem=8G scripts/cpu.sbatch s11_ceiling_analysis.py`（读取已逐条判读的 `src/all_wrong_review.tsv`；只导出待审队列时加 `--extract`） |
| 生成与核验报告 | 先提交 `scripts/cpu.sbatch build_report.py`，完成后提交 `scripts/cpu.sbatch verify_delivery.py` |

对照第 1 轮与第 2 轮的 TF-IDF 预测时应使用同一个固定测试集，并在覆盖前保存旧预测。第 1 轮发布内容在 [历史提交](https://github.com/slyfeness/waimai-sentiment/tree/2d4ba763be101372bfaa2ab1335f90203be02dde) 中可查。运行日志记录实际作业与逐项复核结果。
