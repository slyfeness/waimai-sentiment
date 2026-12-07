# 从数据到智能 · 中文外卖评论情感分类

## 1. 数据获取与理解

数据来自 [XiangPan/waimai_10k](https://huggingface.co/datasets/XiangPan/waimai_10k)。原始 split 为 train，实际字段为 text、label。共 11,987 条，正向（1）4,000 条，负向（0）7,987 条，正向占 33.37%。文本缺失 0 条，空串 0 条。详见 [01_overview](../results/tables/01_overview.md) 和 [01_length_stats](../results/tables/01_length_stats.md)。

中文 BERT 分词后，长度 128 覆盖 99.02%，按 99% 规则选 128。[01_token_coverage](../results/tables/01_token_coverage.md)

![标签分布](../results/figures/01_label_dist.png)

![字符长度分布](../results/figures/01_length_hist.png)

## 2. 数据质量分析

完全重复 7 组、多出 7 行。规范化后重复 58 组、多出 70 行。标签冲突 19 组、涉及 44 行。无意义 0 条，超短 0 条。[02_quality_summary](../results/tables/02_quality_summary.md)、[02_conflicts](../results/tables/02_conflicts.md)、[02_junk](../results/tables/02_junk.md)、[02_short](../results/tables/02_short.md)。

Cleanlab 仅在切分后用训练集 5 折样本外概率，标出 389 条（4.09%），按规则删除 389 条。Codex 逐条复核排序前 50 条，明确错标 47 条、有歧义 3 条、标签没错 0 条。这是高风险样本的定向抽查，不能外推到所有训练样本。[05b_cleanlab_issues](../results/tables/05b_cleanlab_issues.md)、[05b_cleanlab_top50_review](../results/tables/05b_cleanlab_top50_review.md)。

V2 → V3 删除正向 190 条（V2 正向的 6.0%）、负向 199 条（V2 负向的 3.1%），正向占比从 33.2% 降到 32.6%。这一步同时改变了疑似错标的数量和类别比例，本实验不能分离两者的贡献。Cleanlab 沿用第一次运行时的逻辑回归基模型 C=4 和已封存的 V3 训练集。

## 3. 数据处理与样本构造

先用 NFKC、大小写与空白归一化并从分组键去掉标点、空白和符号。先去无意义行，再整组去掉无法消解的标签冲突，最后每组保留最早 row_id。得到 11,898 条后以种子 42 按 8∶1∶1 分层切分。V0 取训练侧原始组，V1 按 key 和 label 去重，V2 使用干净切分，V3 进一步去掉指定疑似错标。验证集与测试集在所有实验中固定。[03_split_summary](../results/tables/03_split_summary.md)

训练各版本与验证、测试集的规范化 key 交集均为 0。测试集 MD5 为 `93499929ad7d5fce1ca359ef739fd1bb`。[切分清单](../data/processed/split_manifest.json)

## 4. 数据分析

只从 V2 训练集统计。用 jieba 分词并去停用词。正向区分词有“好极了”“太赞”，负向有“差评”“差”。少数菜品也可能因重复出现在同类反馈中成为区分词，词项相关性不能解释为情感因果。正向长度中位数 14、负向 20 字，Mann–Whitney U 检验 p=1.275e-118。[04_top_words_pos](../results/tables/04_top_words_pos.md)、[04_top_words_neg](../results/tables/04_top_words_neg.md)、[04_discriminative_words](../results/tables/04_discriminative_words.md)、[04_length_test](../results/tables/04_length_test.md)、[04_negation_contrast](../results/tables/04_negation_contrast.md)。

![正向词云](../results/figures/04_wordcloud_pos.png)

![负向词云](../results/figures/04_wordcloud_neg.png)

![正负区分词](../results/figures/04_top_words_bar.png)

![长度与标签](../results/figures/04_length_vs_label.png)

## 5. 基线方法

字符 1–3 gram TF-IDF 加类别平衡的逻辑回归。每个版本从 [0.25, 1.0, 4.0] 按验证集 Macro-F1 选 C，在相应训练集重训后评估一次测试集。验证集选出的 C 为 V0=4、V1=4、V2=4、V2_WORD=4、V3=4。仍触及扩展网格上界，按预定规则停止扩展。V3 Macro-F1 从第 1 轮的 0.8921 变为 0.8921，V2 jieba 词级变体为 0.8738。[05_tfidf_results](../results/tables/05_tfidf_results.md)

## 6. 模型设计、训练与零样本

用 [hfl/chinese-roberta-wwm-ext](https://huggingface.co/hfl/chinese-roberta-wwm-ext) 初始化中文编码器和二分类头，交叉熵、AdamW、batch 64、学习率 3e-05、2 轮、BF16、TF32、动态补齐。用验证集 Macro-F1 选 checkpoint。四张 A800 各独立运行单卡任务，完成 12/12 次。单次训练与验证用时 17.25–24.10 秒，中位数 21.16 秒。[06_bert_runs](../results/tables/06_bert_runs.md)

![两轮验证曲线](../results/figures/06_bert_curves.png)

零样本用 [Qwen3.5-9B 官方后训练模型](https://huggingface.co/Qwen/Qwen3.5-9B) 的本地权重。关闭 Thinking，贪心最多 8 个 token。提示为“请判断下面这条外卖评论的情感倾向。只回答正面或负面，不要输出其他内容”，随后附原评论。前 50 条只检查输出格式，无效 0 条。全量无效 0 条（0.00%），按错误计入评估。

waimai_10k 已公开多年，无法排除 Qwen3.5-9B 在预训练阶段接触过这些评论。因此，零样本成绩可能偏高。

## 7. 结果与评价

正负比例不均衡，主指标用两类 F1 的算术平均。Accuracy 和各类精确率、召回率、F1 作为补充。BERT 主行是三个种子的均值 ± 样本标准差。单一预测集的区间来自固定测试集样本的 1,000 次 bootstrap。多数类基线按训练集多数标签预测。

| model | test_accuracy | test_macro_f1 | macro_ci_low | macro_ci_high | positive_f1 | negative_f1 | invalid_outputs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BERT V3（3 种子均值 ± 标准差） | 0.908683 ± 0.005403 | 0.896286 ± 0.006279 |  |  | 0.860430 ± 0.008637 | 0.932143 ± 0.003929 | 0 |
| BERT V3 seed 42（错误分析所用） | 0.902521 | 0.889098 | 0.868367 | 0.909387 | 0.850515 | 0.927681 | 0 |
| TF-IDF V3 | 0.904202 | 0.892136 | 0.871951 | 0.910573 | 0.856061 | 0.928212 | 0 |
| Qwen3.5-9B 零样本 | 0.908403 | 0.894276 | 0.873537 | 0.913305 | 0.855629 | 0.932923 | 0 |
| 多数类基线 | 0.667227 | 0.400202 | 0.390681 | 0.409429 | 0 | 0.800403 | 0 |

详见 [07_main_results](../results/tables/07_main_results.md)、[07_per_class_bert_v3_s42](../results/tables/07_per_class_bert_v3_s42.md)、[07_per_class_tfidf_v3](../results/tables/07_per_class_tfidf_v3.md)、[07_per_class_llm_zeroshot](../results/tables/07_per_class_llm_zeroshot.md)。

BERT 12 次运行的验证 Macro-F1 为 0.920–0.931，对应测试分为 0.889–0.909，平均差 2.74 个百分点。TF-IDF 各版平均差 1.18 个百分点。训练与验证、测试组的规范化键均无交集，验证集只在两轮中选 checkpoint。这种差距可能与验证选优以及本次两个各 1,190 条的切分难度差有关，单次切分无法分解两种影响。[06_bert_runs](../results/tables/06_bert_runs.md)、[05_tfidf_results](../results/tables/05_tfidf_results.md)

![BERT seed 42 混淆矩阵](../results/figures/07_confusion_bert_v3_s42.png)

![TF-IDF 混淆矩阵](../results/figures/07_confusion_tfidf_v3.png)

![Qwen3.5-9B 混淆矩阵](../results/figures/07_confusion_llm_zeroshot.png)

## 8. 对比实验

- **比较训练数据版本**。固定验证集和测试集。BERT 同一超参数跨版本和三个种子，TF-IDF 各版按同一扩展网格独立用验证集选 C。V2 → V3 删除正向 190 条（V2 正向的 6.0%）、负向 199 条（V2 负向的 3.1%），正向占比从 33.2% 降到 32.6%。因此 V2 → V3 的差值同时包含清理疑似错标和改变类别比例的作用。[07_exp1_data_versions](../results/tables/07_exp1_data_versions.md)、[07_data_paired_bootstrap](../results/tables/07_data_paired_bootstrap.md)、[07_bert_version_bootstrap](../results/tables/07_bert_version_bootstrap.md)。
- **只换模型**。同一 V3 训练集和测试集，三个 BERT 种子各自与 TF-IDF 比较。配对差值及 95% 区间为 seed 42：-0.0030 [-0.0160, +0.0097]；seed 43：+0.0069 [-0.0060, +0.0210]；seed 44：+0.0086 [-0.0038, +0.0209]。三个区间都覆盖 0，差异不显著，BERT 平均略高 0.42 个百分点。训练和推理用时见 [07_exp2_models](../results/tables/07_exp2_models.md)；第 1 轮 C=4 预测的复核见 [07_exp2_round1_check](../results/tables/07_exp2_round1_check.md)。
- **零样本比较**。Qwen 不训练，使用同一测试集，无效结果计错。[07_main_results](../results/tables/07_main_results.md)
- **泄漏演示**。另在原始数据的独立切分中，15/1199 条（1.25%）测试评论与训练评论共享规范化键。泄漏切分 Macro-F1 0.8786，正规 V2 切分 0.8911。这 15 条中有 6 条在训练中见过相反标签、9 条见过相同标签，两者均见过的有 0 条。原 C=4 模型在“见过”子集中错了 3 条，其中 3 条来自反标签组；该子集 Macro-F1 为 0.7964，扩展网格后为 0.7964，未见过子集为 0.8793。重复键少且混有相反标签，这次演示未显示泄漏导致分数虚高。[07_leakage_demo](../results/tables/07_leakage_demo.md)、[07_leakage_seen_detail](../results/tables/07_leakage_seen_detail.md)

![训练版本对比](../results/figures/07_exp1_data_versions.png)

## 9. 错误案例分析

Codex 逐条阅读 BERT V3 seed 42 的 116 条测试错误。类别可多选，占比以已审样本为分母。疑似标签问题只标记，主指标保留原标签。[09_errors_labeled](../results/tables/09_errors_labeled.md)、[09_error_categories](../results/tables/09_error_categories.md)。

### 反讽（7 条，6.0%）

- 「送餐速度很快，味道就不多评论了。这个时间还能有口热的吃就不错了」 (row_id 9562)。参考 负向，预测 正向，置信度 0.989。称赞速度，刻意回避口味，以吃到热饭作最低标准。
- 「一个多小时…还好当初也不是抱着快点到的希望定的」 (row_id 1070)。参考 正向，预测 负向，置信度 0.975。等了一小时再说本就没指望快，带有明显反讽。
- 「皮蛋瘦肉粥,我一看还以为是白粥。。。」 (row_id 1032)。参考 正向，预测 负向，置信度 0.896。把皮蛋瘦肉粥说成白粥以暗示配料少。

### 正负混合（48 条，41.4%）

- 「菜还行，送餐的路不熟，一个小时才到」 (row_id 3797)。参考 正向，预测 负向，置信度 0.996。菜尚可，但送餐路线和用时不佳。
- 「送餐少送了一份，打了电话又送一次，还赠送了果醋和粽子，没多少钱的东西让人家跑了两趟也挺不好意思！」 (row_id 3382)。参考 正向，预测 负向，置信度 0.996。先漏送，再补送赠品，结尾表达体谅。
- 「送的有点慢，味道很好！」 (row_id 4337)。参考 负向，预测 正向，置信度 0.994。配送偏慢，味道很好。

### 否定（37 条，31.9%）

- 「没有及第好吃，话说也太慢了，等了快俩小时。」 (row_id 3317)。参考 正向，预测 负向，置信度 0.998。否定口味且抱怨两小时等待。
- 「宫爆鸡丁没放辣椒，简直了，也就因为家里有小朋友不能吃辣，不然就直接倒了，太难吃了」 (row_id 3679)。参考 正向，预测 负向，置信度 0.997。没放辣椒并称太难吃，整体在抱怨。
- 「盖饭没给筷子啊，给了俩手套。。。。」 (row_id 988)。参考 正向，预测 负向，置信度 0.995。没给筷子的投诉，手套对比加强不满。

### 疑似标签错误（36 条，31.0%）

- 「九点多订的餐、等了两个多小时。速度太慢了。」 (row_id 2024)。参考 正向，预测 负向，置信度 0.998。明确投诉超时两小时，与正向参考相反。
- 「送餐有够慢，说是一个小时，结果快两个小时才到，我总觉得是商家一个小时才出餐，送餐时间也长」 (row_id 1619)。参考 正向，预测 负向，置信度 0.998。从出餐到配送均抱怨太慢，与正向标签不符。
- 「很好吃！快递大叔很辛苦！」 (row_id 9563)。参考 负向，预测 正向，置信度 0.998。称赞好吃并感谢配送员，未见负面评价。

### 信息不足/超短（8 条，6.9%）

- 「取消订单了。」 (row_id 3770)。参考 正向，预测 负向，置信度 0.992。只陈述订单取消，缺少原因和态度。
- 「锅底怎么是13？」 (row_id 65)。参考 正向，预测 负向，置信度 0.989。只询问锅底价格，无法确定是否在抱怨。
- 「我这人很少打5星」 (row_id 1740)。参考 正向，预测 负向，置信度 0.933。只说很少打五星，未明确这单实际几星。

### 其他（10 条，8.6%）

- 「如果饼薄一些，加点辣酱或者麻酱会更好吃！」 (row_id 4983)。参考 负向，预测 正向，置信度 0.977。用条件句提出饼太厚和缺酱的改进意见，“更好吃”只是期望。
- 「今天比平时慢了」 (row_id 3422)。参考 正向，预测 负向，置信度 0.948。相对以往变慢，只有轻度负面信息。
- 「太甜了，像鱼香肉丝」 (row_id 5656)。参考 负向，预测 正向，置信度 0.928。“太甜”是口味投诉，“像鱼香肉丝”说明偏甜。

### TF-IDF 与 BERT 错例交叉

- TF-IDF 错、BERT 对共 24 条。
  - 「真的优惠！！送的不慢！！」 (row_id 524)。参考 正向，BERT 正向，TF-IDF 负向。“不慢”是否定负面属性，孤立的“慢”容易带偏。
  - 「速度太快了。。。定的12点11点17就到了」 (row_id 1058)。参考 正向，BERT 正向，TF-IDF 负向。测试标签把更早送达视为正向，但提前是否造成不便缺少语境。
  - 「早早就下单了，早早送来」 (row_id 1142)。参考 正向，BERT 正向，TF-IDF 负向。短文本重复“早早”，BERT 采用了送达时效的正向解释。
- TF-IDF 对、BERT 错共 26 条。
  - 「送餐很快，可是为啥没餐具呢，用手吃？幸好送餐师傅给了两双百度餐具。」 (row_id 372)。参考 正向，BERT 负向，TF-IDF 正向。漏餐具与配送员补救共存，模型对结尾补救的权重不同。
  - 「牛肉、大肠稍微有点少。」 (row_id 564)。参考 正向，BERT 负向，TF-IDF 正向。文字只有分量偏少，参考正向可疑。TF-IDF 匹配参考不代表解释更合理。
  - 「点过中份感觉有点小小吃不饱，结果点了个大份，没把我撑死，这也太大了吧！！！」 (row_id 965)。参考 正向，BERT 负向，TF-IDF 正向。“吃不饱”和“撑死”分别对应中、大份，模型可能忽略转折和语气。

这些个案提示模型在否定范围、配送补救与整体评价上做出不同判断。单个文本不足以证明模型学到了某一条规则。[09_tfidf_vs_bert](../results/tables/09_tfidf_vs_bert.md)

### 共同错例与标签质量

BERT V3 seed 42、TF-IDF V3 和 Qwen3.5-9B 在 68 条测试样本上全部判错（5.7%）；进一步要求 BERT 三个种子全错时仍有 61 条。对共同错例逐条阅读后，34 条为疑似标签错误，13 条为标签标准不一致，17 条为真难例，4 条为信息不足。原 BERT 错例审阅中也有 36/116 条（31.0%）被标为疑似标签错误。[11_error_overlap](../results/tables/11_error_overlap.md)、[11_all_wrong_review](../results/tables/11_all_wrong_review.md)、[11_all_wrong_categories](../results/tables/11_all_wrong_categories.md)。

![三模型错例交集](../results/figures/11_error_overlap.png)

- 「送餐师傅很快,可是菜品一般,感觉都不新鲜」（row_id 773，参考 正向，真难例）。认可配送速度，又明确批评菜品普通且不新鲜，没有交代哪一项决定总体感受。
- 「米饭太硬了，有的还没熟」（row_id 1686，参考 正向，疑似标签错误）。评价米饭过硬甚至没熟，明确指向食品质量问题。
- 「总体很好，不过满百送的可乐呢？怎么没见到？」（row_id 3769，参考 正向，标签标准不一致）。直接说“总体很好”，同时投诉没收到满百赠饮；整体评价与单项履约不是同一口径。
- 「取消订单了。」（row_id 3770，参考 正向，信息不足）。只记录取消订单，取消方、原因和态度均未写出。
- 「海鲜乌冬面很好吃」（row_id 6623，参考 负向，疑似标签错误）。直接称海鲜乌冬面“很好吃”，没有附带负面条件。

**上限敏感性分析（推测）**。假设这 34 条确为错标，只在补充分析中排除，保留其余 1,156 条。Macro-F1 为 BERT V3 seed 42 0.9186、TF-IDF V3 0.9215、Qwen3.5-9B 0.9244。因为排除对象本来就是三个模型的共同错例，分数上升并不能单独证实标签错误，也不能据此估计固定模型上限。主表仍用原始标签和全部 1,190 条样本。[11_ceiling_estimate](../results/tables/11_ceiling_estimate.md)

## 10. 从数据到智能过程分析

![数据处理与模型变化](../results/figures/10_data_to_intelligence.png)

- 去重。TF-IDF Macro-F1 变化 -0.0018，BERT 三种子均值变化 -0.0052；BERT 两侧种子标准差分别为 0.0070 和 0.0015。
- 再去冲突和无意义。TF-IDF Macro-F1 变化 +0.0009，BERT 三种子均值变化 +0.0032；BERT 两侧种子标准差分别为 0.0015 和 0.0033。
- 再用 Cleanlab。TF-IDF Macro-F1 变化 +0.0010，BERT 三种子均值变化 -0.0028；BERT 两侧种子标准差分别为 0.0033 和 0.0063。

规范化重复的多出行占 0.6%，冲突行占 0.4%。没有无意义评论或超短评论，最短 5 字，原数据可能已做过长度筛选。清洗前后的分数变化和不同种子带来的波动处在相近量级。BERT V1 与 V2 的均值差超过 V1 自身的一个标准差，所以不能逐项用“一倍标准差”判断显著性。用三个种子的正类概率均值（阈值 0.5）生成各版本预测后，相邻版本的三个配对区间都覆盖 0。TF-IDF 的相邻版本配对区间也都覆盖 0。[07_bert_version_bootstrap](../results/tables/07_bert_version_bootstrap.md)、[07_data_paired_bootstrap](../results/tables/07_data_paired_bootstrap.md)。

这批数据上，清洗的主要价值是保证评测可信：按规范化键分组切分，并清理冲突组后，训练与验证、测试键的交集都为零。本次没有观测到稳定的分数提升。

**标签质量可能限制了当前评分。** 三个模型共有 68 条错例，其中 34 条疑似标签错误、13 条存在标注口径问题。排除前一类后的描述性结果约为 0.92，提示即使模型能力更强，固定参考标签也可能压低测得的分数。这批证据没有建立 0.90 或其他数值的硬上限。后续需独立复标并增加外部测试，才能量化标签噪声对模型比较的影响。[11_all_wrong_review](../results/tables/11_all_wrong_review.md)、[11_ceiling_estimate](../results/tables/11_ceiling_estimate.md)。

### 复现方式

按 [REPRODUCE.md](../REPRODUCE.md) 在 Slurm 复现。种子、切分与超参数见 [config.yaml](../configs/config.yaml)。

### 运行环境

祝融 Ubuntu 22.04.4 LTS，Python 3.11.16，PyTorch 2.10.0+cu128，CUDA 12.8，4 张 NVIDIA A800 80GB。[完整 preflight](../results/logs/env.txt) 和 [pip freeze](../results/logs/pip_freeze.txt)。
