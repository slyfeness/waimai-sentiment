import time

from common import CONFIG, DATA, FIGURES, LOGS, PREDS, ROOT, TABLES, VERSIONS, assert_test_untouched, get_split, load_json, log_step, read_csv


def main():
    started=time.monotonic()
    assert_test_untouched()
    about=read_csv(TABLES/"01_overview.csv").iloc[0]
    token=read_csv(TABLES/"01_token_coverage.csv").iloc[0]
    quality=read_csv(TABLES/"02_quality_summary.csv").set_index("issue")
    split=load_json(DATA/"processed/split_manifest.json")
    clean=split["cleaning"]
    cl=load_json(LOGS/"05b_summary.json")
    reviewed=read_csv(TABLES/"05b_cleanlab_review_summary.csv").set_index("review")
    length=read_csv(TABLES/"04_length_test.csv").iloc[0]
    exp=read_csv(TABLES/"07_exp1_data_versions.csv").set_index("version")
    diff=read_csv(TABLES/"07_exp2_models.csv").iloc[0]
    res=read_csv(TABLES/"07_main_results.csv")
    err=read_csv(TABLES/"09_errors_labeled.csv")
    error_count=read_csv(TABLES/"09_error_categories.csv")
    compare=read_csv(TABLES/"09_tfidf_vs_bert.csv")
    counts=read_csv(TABLES/"09_tfidf_vs_bert_counts.csv")
    leak=read_csv(TABLES/"07_leakage_demo.csv")
    z=load_json(LOGS/"zeroshot.json")
    hardware=load_json(LOGS/"env_hardware.json")
    bert_runs=read_csv(TABLES/"06_bert_runs.csv")
    metrics=read_csv(TABLES/"05_tfidf_results.csv").set_index("version")
    acceptable=(len(bert_runs)==len(VERSIONS)*len(CONFIG["bert_seeds"]))
    assert all(value==0 for value in split["key_overlap"].values())
    assert int(about.total)==int(about.positive)+int(about.negative)
    test=get_split("test")
    files=[*[f"tfidf_{v}.csv" for v in VERSIONS],"tfidf_v2_word.csv","llm_zeroshot.csv"]
    files.extend(f"bert_{x.version}_s{x.seed}.csv" for x in bert_runs.itertuples())
    for filename in files:
        p=read_csv(PREDS/filename)
        assert p[["row_id","label"]].equals(test[["row_id","label"]]),filename
    images=list(FIGURES.glob("*.png"))
    from PIL import Image
    for path in images:
        with Image.open(path) as i:
            assert i.width>0 and i.height>0
            i.load()

    def link(name,title=None):
        return f"[{title or name}](../results/tables/{name}.md)"

    def fig(name,title):
        return f"![{title}](../results/figures/{name}.png)"

    def quote(value):
        return str(value).replace("\n"," ").replace("|","\\|")

    label={1:"正向",0:"负向"}
    paired=(f"配对差值为 {diff.difference:+.4f}，95% CI [{diff.paired_ci_low:+.4f}, {diff.paired_ci_high:+.4f}]，"
            + ("区间含 0，差异不显著。" if diff.paired_ci_low<=0<=diff.paired_ci_high else f"{diff.interpretation}。"))
    n_runs=len(bert_runs)
    times=bert_runs.train_seconds
    n_gpu=sum(x["available"] for x in hardware["cards"])
    text=[
        "# 从数据到智能 · 中文外卖评论情感分类",
        "",
        "## 1. 数据获取与理解",
        "",
        f"数据来自 [XiangPan/waimai_10k](https://huggingface.co/datasets/XiangPan/waimai_10k)。原始 split 为 train，实际字段为 text、label。共 {int(about.total):,} 条，正向（1）{int(about.positive):,} 条，负向（0）{int(about.negative):,} 条，正向占 {about.positive_fraction:.2%}。文本缺失 {int(about.missing_text)} 条，空串 {int(about.empty_string)} 条。详见 {link('01_overview')} 和 {link('01_length_stats')}。",
        "",
        f"中文 BERT 分词后，长度 {int(token.initial_max_length)} 覆盖 {token.initial_coverage:.2%}，按 99% 规则选 {int(token.selected_max_length)}。{link('01_token_coverage')}",
        "",
        fig("01_label_dist","标签分布"),
        "",
        fig("01_length_hist","字符长度分布"),
        "",
        "## 2. 数据质量分析",
        "",
        f"完全重复 {int(quality.loc['exact_duplicate','groups'])} 组、多出 {int(float(quality.loc['exact_duplicate','extra_rows']))} 行。规范化后重复 {int(quality.loc['normalized_duplicate','groups'])} 组、多出 {int(float(quality.loc['normalized_duplicate','extra_rows']))} 行。标签冲突 {int(quality.loc['label_conflict','groups'])} 组、涉及 {int(quality.loc['label_conflict','rows'])} 行。无意义 {int(quality.loc['junk','rows'])} 条，超短 {int(quality.loc['short','rows'])} 条。{link('02_quality_summary')}、{link('02_conflicts')}、{link('02_junk')}、{link('02_short')}。",
        "",
        f"Cleanlab 仅在切分后用训练集 {cl['folds']} 折样本外概率，标出 {cl['flagged']} 条（{cl['flagged_fraction']:.2%}），按规则删除 {cl['removed']} 条。Codex 逐条复核排序前 50 条，明确错标 {reviewed.loc['确实标错','count']} 条、有歧义 {reviewed.loc['有歧义','count']} 条、标签没错 {reviewed.loc['标签没错','count']} 条。这是高风险样本的定向抽查，不能外推到所有训练样本。{link('05b_cleanlab_issues')}、{link('05b_cleanlab_top50_review')}。",
        "",
        "## 3. 数据处理与样本构造",
        "",
        f"先用 NFKC、大小写与空白归一化并从分组键去掉标点、空白和符号。先去无意义行，再整组去掉无法消解的标签冲突，最后每组保留最早 row_id。得到 {clean['clean_unique_rows']:,} 条后以种子 42 按 8∶1∶1 分层切分。V0 取训练侧原始组，V1 按 key 和 label 去重，V2 使用干净切分，V3 进一步去掉指定疑似错标。验证集与测试集在所有实验中固定。{link('03_split_summary')}",
        "",
        f"训练各版本与验证、测试集的规范化 key 交集均为 0。测试集 MD5 为 `{split['test_md5']}`。[切分清单](../data/processed/split_manifest.json)",
        "",
        "## 4. 数据分析",
        "",
        f"只从 V2 训练集统计。用 jieba 分词并去停用词。正向区分词有“好极了”“太赞”，负向有“差评”“差”。少数菜品也可能因重复出现在同类反馈中成为区分词，词项相关性不能解释为情感因果。正向长度中位数 {length.positive_median:g}、负向 {length.negative_median:g} 字，Mann–Whitney U 检验 p={length.p:.4g}。{link('04_top_words_pos')}、{link('04_top_words_neg')}、{link('04_discriminative_words')}、{link('04_length_test')}、{link('04_negation_contrast')}。",
        "",
        fig("04_wordcloud_pos","正向词云"),
        "",
        fig("04_wordcloud_neg","负向词云"),
        "",
        fig("04_top_words_bar","正负区分词"),
        "",
        fig("04_length_vs_label","长度与标签"),
        "",
        "## 5. 基线方法",
        "",
        f"字符 1–3 gram TF-IDF 加类别平衡的逻辑回归。每个版本从 {CONFIG['tfidf']['C_grid']} 按验证集 Macro-F1 选 C，在相应训练集重训后评估一次测试集。V3 Macro-F1 为 {metrics.loc['v3','test_macro_f1']:.4f}，V2 jieba 词级变体为 {metrics.loc['v2_word','test_macro_f1']:.4f}。{link('05_tfidf_results')}",
        "",
        "## 6. 模型设计、训练与零样本",
        "",
        f"用 [hfl/chinese-roberta-wwm-ext](https://huggingface.co/hfl/chinese-roberta-wwm-ext) 初始化中文编码器和二分类头，交叉熵、AdamW、batch {CONFIG['bert']['batch_size']}、学习率 {CONFIG['bert']['lr']}、{CONFIG['bert']['epochs']} 轮、BF16、TF32、动态补齐。用验证集 Macro-F1 选 checkpoint。四张 A800 各独立运行单卡任务，完成 {n_runs}/12 次。单次训练与验证用时 {times.min():.2f}–{times.max():.2f} 秒，中位数 {times.median():.2f} 秒。{link('06_bert_runs')}",
        "",
        fig("06_bert_curves","两轮验证曲线"),
        "",
        f"零样本用 [Qwen3.5-9B 官方后训练模型](https://huggingface.co/Qwen/Qwen3.5-9B) 的本地权重。关闭 Thinking，贪心最多 {z['max_new_tokens']} 个 token。提示为“请判断下面这条外卖评论的情感倾向。只回答正面或负面，不要输出其他内容”，随后附原评论。前 {z['pilot_rows']} 条只检查输出格式，无效 {z['pilot_invalid']} 条。全量无效 {z['invalid']} 条（{z['invalid_fraction']:.2%}），按错误计入评估。",
        "",
        "## 7. 结果与评价",
        "",
        "正负比例不均衡，主指标用两类 F1 的算术平均。Accuracy 和各类精确率、召回率、F1 作为补充。区间来自测试样本的 1,000 次 bootstrap。多数类基线按训练集多数标签预测。",
        "",
        (TABLES/"07_main_results.md").read_text(encoding="utf-8").strip(),
        "",
        f"详见 {link('07_main_results')}、{link('07_per_class_bert_v3_s42')}、{link('07_per_class_tfidf_v3')}、{link('07_per_class_llm_zeroshot')}。",
        "",
        fig("07_confusion_bert_v3_s42","BERT 混淆矩阵"),
        "",
        fig("07_confusion_tfidf_v3","TF-IDF 混淆矩阵"),
        "",
        fig("07_confusion_llm_zeroshot","Qwen3.5-9B 混淆矩阵"),
        "",
        "## 8. 对比实验",
        "",
        f"- **只换训练数据**。固定验证、测试及其余设置。BERT 同一超参数跨版本和三个种子。TF-IDF 每版本用相同网格及规则独立选 C；本次各版本均选 C={metrics.loc['v3','c']:g}。{link('07_exp1_data_versions')}、{link('07_data_paired_bootstrap')}。",
        f"- **只换模型**。同一 V3 训练集和同一测试集，主比较用 BERT seed 42。{paired}训练和推理用时见 {link('07_exp2_models')}，CPU 和 GPU 耗时只作当前环境的实测记录。",
        f"- **零样本比较**。Qwen 不训练，使用同一测试集。无效结果计错，报告行与其他模型口径一致。{link('07_main_results')}",
        f"- **泄漏演示**。另从原始数据随机切分，测试集中有 {int(leak.iloc[1].rows)}/{int(leak.iloc[0].rows)} 条（{float(leak.iloc[0].seen_fraction):.2%}）在训练中出现过相同 key。泄漏切分 Macro-F1 {float(leak.iloc[0].macro_f1):.4f}，正规 V2 切分 {float(leak.iloc[3].macro_f1):.4f}。这次泄漏切分总分没有更高。测试集不同且重叠子集很小，这两个分数无法单独估计泄漏造成的分数变化。{link('07_leakage_demo')}",
        "",
        fig("07_exp1_data_versions","训练版本对比"),
        "",
        "## 9. 错误案例分析",
        "",
        f"Codex 逐条阅读 BERT V3 seed 42 的 {len(err)} 条测试错误。类别可多选，占比以已审样本为分母。疑似标签问题只标记，主指标保留原标签。{link('09_errors_labeled')}、{link('09_error_categories')}。",
        "",
    ]
    for row in error_count.itertuples():
        text.append(f"### {row.category}（{row.count} 条，{row.fraction:.1%}）")
        text.append("")
        items=err.loc[err.category.str.split("、").map(lambda tags: row.category in tags)].head(3)
        for x in items.itertuples():
            text.append(f'- 「{quote(x.text)}」 (row_id {x.row_id})。参考 {label[x.label]}，预测 {label[x.pred]}，置信度 {x.confidence:.3f}。{x.reason}')
        text.append("")
    text.extend(["### TF-IDF 与 BERT 错例交叉", ""])
    reasons={
        524:"“不慢”是否定负面属性，孤立的“慢”容易带偏。",
        1058:"测试标签把更早送达视为正向，但提前是否造成不便缺少语境。",
        1142:"短文本重复“早早”，BERT 采用了送达时效的正向解释。",
        372:"漏餐具与配送员补救共存，模型对结尾补救的权重不同。",
        564:"文字只有分量偏少，参考正向可疑。TF-IDF 匹配参考不代表解释更合理。",
        965:"“吃不饱”和“撑死”分别对应中、大份，模型可能忽略转折和语气。",
    }
    for row in counts.itertuples():
        text.append(f"- {row.direction}共 {row.rows} 条。")
        for x in compare[compare.direction.eq(row.direction)].itertuples():
            text.append(f'  - 「{quote(x.text)}」 (row_id {x.row_id})。参考 {label[x.label]}，BERT {label[x.pred_bert]}，TF-IDF {label[x.pred_tfidf]}。{reasons[x.row_id]}')
    text.extend([
        "",
        f"这些个案提示模型在否定范围、配送补救与整体评价上做出不同判断。单个文本不足以证明模型学到了某一条规则。{link('09_tfidf_vs_bert')}",
        "",
        "## 10. 从数据到智能过程分析",
        "",
        fig("10_data_to_intelligence","数据处理与模型变化"),
        "",
    ])
    steps=[("去重", "v0", "v1"),("再去冲突和无意义", "v1", "v2"),("再用 Cleanlab", "v2", "v3")]
    for title,left,right in steps:
        da=exp.loc[right,"tfidf_macro_f1"]-exp.loc[left,"tfidf_macro_f1"]
        db=exp.loc[right,"bert_mean"]-exp.loc[left,"bert_mean"]
        text.append(f"- {title}。TF-IDF Macro-F1 变化 {da:+.4f}，BERT 三种子均值变化 {db:+.4f}。")
    for col,title in (("tfidf_macro_f1","TF-IDF"),("bert_mean","BERT")):
        changes=[(stage,exp.loc[right,col]-exp.loc[left,col]) for stage,left,right in steps]
        largest=max(changes,key=lambda x:abs(x[1]))
        smallest=min(changes,key=lambda x:abs(x[1]))
        text.append(f"- 对 {title}，本次观察到的最大绝对变化出现在“{largest[0]}”（{largest[1]:+.4f}），最小变化出现在“{smallest[0]}”（{smallest[1]:+.4f}）。这些是描述性变化。")
    text.append(f"- 固定 V3，仅换 BERT。三种子均值与 TF-IDF 的描述性差值为 {exp.loc['v3','bert_mean']-exp.loc['v3','tfidf_macro_f1']:+.4f}；seed 42 的显著性见配对区间。")
    text.extend([
        "",
        "本实验的清洗策略首先保证独立测试，分数改善需要由观测和区间单独判断。可进一步复核疑似错标和混合情感、增加按商家和时间分层的外部分布测试。当前数据只有文本和二元标签，无法可靠区分用户原意、订单上下文和标注标准差异。",
        "",
        "### 复现方式",
        "",
        "按 [README.md](../README.md) 在 Slurm 重跑。种子、切分与超参数见 [config.yaml](../configs/config.yaml)。",
        "",
        "### 运行环境",
        "",
        f"祝融 Ubuntu 22.04.4 LTS，Python {hardware['python']}，PyTorch {hardware['torch']}，CUDA {hardware['cuda']}，{n_gpu} 张 NVIDIA A800 80GB。[完整 preflight](../results/logs/env.txt) 和 [pip freeze](../results/logs/pip_freeze.txt)。",
        "",
    ])
    if not acceptable:
        text[0:1]=[text[0],"","部分 BERT 任务未完成，见运行日志。"]
    (ROOT/"report/report.md").write_text("\n".join(text),encoding="utf-8")
    log_step(10,started,f"- 报告涵盖十个环节。重新核验全部 {len(files)} 份预测的 row_id、标签和测试集 MD5，成功读取 {len(images)} 张 PNG。BERT 运行完成 {n_runs} 次。")


if __name__=="__main__":
    main()
