# 中文外卖评论情感分类 · waimai_10k

本项目比较 TF-IDF、BERT 与本地 Qwen3.5-9B 的情感分类效果，并检验去重、标签冲突处理、Cleanlab 与数据泄漏对评测的影响。数据来源为 [XiangPan/waimai_10k](https://huggingface.co/datasets/XiangPan/waimai_10k)。

- [完整实验报告](report/report.md)
- [主结果](results/tables/07_main_results.md) · [V0–V3 对比](results/tables/07_exp1_data_versions.md) · [泄漏演示](results/tables/07_leakage_demo.md) · [错误分析](results/tables/09_error_categories.md)
- [全部表格](results/tables/) · [全部图表](results/figures/) · [18 份逐条预测](results/preds/) · [运行日志](results/logs/)
- [复现步骤](REPRODUCE.md) · [配置](configs/config.yaml) · [切分清单](data/processed/) · [文件校验](SHA256SUMS.txt)

逐条预测保留样本 ID、标签、模型预测以及原有分数或原始输出。公开预测与切分文件不重复分发评论文本；切分清单中的校验值对应服务器上的原始 CSV。报告和分析表保留所引用的评论片段。完整输入数据、缓存和模型权重留在实验服务器。
