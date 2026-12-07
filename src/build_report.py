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
    pair=read_csv(TABLES/"07_exp2_models.csv")
    seed_pairs=pair.loc[pair.seed.ne("mean")].copy()
    seed_pairs[["paired_ci_low","paired_ci_high"]]=seed_pairs[["paired_ci_low","paired_ci_high"]].astype(float)
    mean_diff=float(pair.loc[pair.seed.eq("mean"),"difference"].iloc[0])
    res=read_csv(TABLES/"07_main_results.csv")
    ceilings=load_json(LOGS/"11_ceiling_summary.json")
    ceiling_counts=ceilings["categories"]
    leakage=load_json(LOGS/"07_leakage_seen_summary.json")
    leak_detail=read_csv(TABLES/"07_leakage_seen_detail.csv")
    split_rows=read_csv(TABLES/"03_split_summary.csv").set_index("version")
    original_tfidf=read_csv(ROOT/"revision2/round1/tables/05_tfidf_results.csv").set_index("version")
    bert_full_review=read_csv(TABLES/"11_all_wrong_review.csv")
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
    comparison_direction="略高" if mean_diff>0 else ("略低" if mean_diff<0 else "持平")
    significant=[row for row in seed_pairs.itertuples() if not row.paired_ci_low<=0<=row.paired_ci_high]
    if significant:
        paired="；".join(f"seed {row.seed} {row.interpretation}" for row in significant)+"。"
    else:
        paired=f"三个区间都覆盖 0，差异不显著，BERT 平均{comparison_direction} {abs(mean_diff)*100:.2f} 个百分点。"
    seed_intervals="；".join(f"seed {row.seed}：{row.difference:+.4f} [{row.paired_ci_low:+.4f}, {row.paired_ci_high:+.4f}]"
                             for row in seed_pairs.itertuples())
    train2,train3=(split_rows.loc[v] for v in ("v2","v3"))
    dropped_pos=int(train2.positive-train3.positive)
    dropped_neg=int(train2.negative-train3.negative)
    mix=f"V2 → V3 删除正向 {dropped_pos} 条（V2 正向的 {dropped_pos/train2.positive:.1%}）、负向 {dropped_neg} 条（V2 负向的 {dropped_neg/train2.negative:.1%}），正向占比从 {train2.positive_fraction:.1%} 降到 {train3.positive_fraction:.1%}。"
    c_values="、".join(f"{key.upper()}={metrics.loc[key,'c']:g}" for key in metrics.index)
    c_boundary=("仍触及扩展网格上界，按预定规则停止扩展。"
                if metrics.c.max()==max(CONFIG["tfidf"]["C_grid"]) else "各版最优值均在扩展网格内部。")
    bert_gap=bert_runs.val_macro_f1-bert_runs.test_macro_f1
    tfidf_gap=metrics.val_macro_f1-metrics.test_macro_f1
    missed=leak_detail.loc[leak_detail.original_c4_prediction.ne(leak_detail.test_label)]
    opposite_misses=int(missed.opposite_label_train_rows.gt(0).sum())
    near_ceiling="、".join(f"{r['model']} {r['macro_f1_after_exclusion_sensitivity_only']:.4f}" for r in ceilings["estimate"])
    bert_suspects=int(error_count.loc[error_count.category.eq("疑似标签错误"),"count"].iloc[0])
    min_length=min(int(x) for x in read_csv(TABLES/"01_length_stats.csv")["min"])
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
        f"{mix}这一步同时改变了疑似错标的数量和类别比例，本实验不能分离两者的贡献。Cleanlab 沿用第一次运行时的逻辑回归基模型 C={CONFIG['cleanlab']['base_c']:g} 和已封存的 V3 训练集。",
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
        f"字符 1–3 gram TF-IDF 加类别平衡的逻辑回归。每个版本从 {CONFIG['tfidf']['C_grid']} 按验证集 Macro-F1 选 C，在相应训练集重训后评估一次测试集。验证集选出的 C 为 {c_values}。{c_boundary}V3 Macro-F1 从第 1 轮的 {original_tfidf.loc['v3','test_macro_f1']:.4f} 变为 {metrics.loc['v3','test_macro_f1']:.4f}，V2 jieba 词级变体为 {metrics.loc['v2_word','test_macro_f1']:.4f}。{link('05_tfidf_results')}",
        "",
        "## 6. 模型设计、训练与零样本",
        "",
        f"用 [hfl/chinese-roberta-wwm-ext](https://huggingface.co/hfl/chinese-roberta-wwm-ext) 初始化中文编码器和二分类头，交叉熵、AdamW、batch {CONFIG['bert']['batch_size']}、学习率 {CONFIG['bert']['lr']}、{CONFIG['bert']['epochs']} 轮、BF16、TF32、动态补齐。用验证集 Macro-F1 选 checkpoint。四张 A800 各独立运行单卡任务，完成 {n_runs}/12 次。单次训练与验证用时 {times.min():.2f}–{times.max():.2f} 秒，中位数 {times.median():.2f} 秒。{link('06_bert_runs')}",
        "",
        fig("06_bert_curves","两轮验证曲线"),
        "",
        f"零样本用 [Qwen3.5-9B 官方后训练模型](https://huggingface.co/Qwen/Qwen3.5-9B) 的本地权重。关闭 Thinking，贪心最多 {z['max_new_tokens']} 个 token。提示为“请判断下面这条外卖评论的情感倾向。只回答正面或负面，不要输出其他内容”，随后附原评论。前 {z['pilot_rows']} 条只检查输出格式，无效 {z['pilot_invalid']} 条。全量无效 {z['invalid']} 条（{z['invalid_fraction']:.2%}），按错误计入评估。",
        "",
        "waimai_10k 已公开多年，无法排除 Qwen3.5-9B 在预训练阶段接触过这些评论。因此，零样本成绩可能偏高。",
        "",
        "## 7. 结果与评价",
        "",
        "正负比例不均衡，主指标用两类 F1 的算术平均。Accuracy 和各类精确率、召回率、F1 作为补充。BERT 主行是三个种子的均值 ± 样本标准差。单一预测集的区间来自固定测试集样本的 1,000 次 bootstrap。多数类基线按训练集多数标签预测。",
        "",
        (TABLES/"07_main_results.md").read_text(encoding="utf-8").strip(),
        "",
        f"详见 {link('07_main_results')}、{link('07_per_class_bert_v3_s42')}、{link('07_per_class_tfidf_v3')}、{link('07_per_class_llm_zeroshot')}。",
        "",
        f"BERT 12 次运行的验证 Macro-F1 为 {bert_runs.val_macro_f1.min():.3f}–{bert_runs.val_macro_f1.max():.3f}，对应测试分为 {bert_runs.test_macro_f1.min():.3f}–{bert_runs.test_macro_f1.max():.3f}，平均差 {bert_gap.mean()*100:.2f} 个百分点。TF-IDF 各版平均差 {tfidf_gap.mean()*100:.2f} 个百分点。训练与验证、测试组的规范化键均无交集，验证集只在两轮中选 checkpoint。这种差距可能与验证选优以及本次两个各 {len(test):,} 条的切分难度差有关，单次切分无法分解两种影响。{link('06_bert_runs')}、{link('05_tfidf_results')}",
        "",
        fig("07_confusion_bert_v3_s42","BERT seed 42 混淆矩阵"),
        "",
        fig("07_confusion_tfidf_v3","TF-IDF 混淆矩阵"),
        "",
        fig("07_confusion_llm_zeroshot","Qwen3.5-9B 混淆矩阵"),
        "",
        "## 8. 对比实验",
        "",
        f"- **比较训练数据版本**。固定验证集和测试集。BERT 同一超参数跨版本和三个种子，TF-IDF 各版按同一扩展网格独立用验证集选 C。{mix}因此 V2 → V3 的差值同时包含清理疑似错标和改变类别比例的作用。{link('07_exp1_data_versions')}、{link('07_data_paired_bootstrap')}、{link('07_bert_version_bootstrap')}。",
        f"- **只换模型**。同一 V3 训练集和测试集，三个 BERT 种子各自与 TF-IDF 比较。配对差值及 95% 区间为 {seed_intervals}。{paired}训练和推理用时见 {link('07_exp2_models')}；第 1 轮 C=4 预测的复核见 {link('07_exp2_round1_check')}。",
        f"- **零样本比较**。Qwen 不训练，使用同一测试集，无效结果计错。{link('07_main_results')}",
        f"- **泄漏演示**。另在原始数据的独立切分中，{int(leak.iloc[1].rows)}/{int(leak.iloc[0].rows)} 条（{float(leak.iloc[0].seen_fraction):.2%}）测试评论与训练评论共享规范化键。泄漏切分 Macro-F1 {float(leak.iloc[0].macro_f1):.4f}，正规 V2 切分 {float(leak.iloc[3].macro_f1):.4f}。这 {leakage['seen_rows']} 条中有 {leakage['opposite_label']} 条在训练中见过相反标签、{leakage['same_label']} 条见过相同标签，两者均见过的有 {leakage['both_label_types']} 条。原 C=4 模型在“见过”子集中错了 {len(missed)} 条，其中 {opposite_misses} 条来自反标签组；该子集 Macro-F1 为 {leakage['old_seen_macro_f1']:.4f}，扩展网格后为 {float(leak.iloc[1].macro_f1):.4f}，未见过子集为 {float(leak.iloc[2].macro_f1):.4f}。重复键少且混有相反标签，这次演示未显示泄漏导致分数虚高。{link('07_leakage_demo')}、{link('07_leakage_seen_detail')}",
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
            text.append(f'  - 「{quote(x.text)}」 (row_id {x.row_id})。参考 {label[x.label]}，BERT {label[x.pred_bert]}，TF-IDF {label[x.pred_tfidf]}。{reasons.get(x.row_id, "该例保留为同一样本上的预测对照。")}')
    text.extend([
        "",
        f"这些个案提示模型在否定范围、配送补救与整体评价上做出不同判断。单个文本不足以证明模型学到了某一条规则。{link('09_tfidf_vs_bert')}",
        "",
        "### 共同错例与标签质量",
        "",
        f"BERT V3 seed 42、TF-IDF V3 和 Qwen3.5-9B 在 {ceilings['all_wrong']} 条测试样本上全部判错（{ceilings['all_wrong']/ceilings['test_rows']:.1%}）；进一步要求 BERT 三个种子全错时仍有 {ceilings['strict_all_wrong']} 条。对共同错例逐条阅读后，{ceiling_counts['疑似标签错误']} 条为疑似标签错误，{ceiling_counts['标签标准不一致']} 条为标签标准不一致，{ceiling_counts['真难例']} 条为真难例，{ceiling_counts['信息不足']} 条为信息不足。原 BERT 错例审阅中也有 {bert_suspects}/{len(err)} 条（{bert_suspects/len(err):.1%}）被标为疑似标签错误。{link('11_error_overlap')}、{link('11_all_wrong_review')}、{link('11_all_wrong_categories')}。",
        "",
        fig("11_error_overlap","三模型错例交集"),
        "",
        *[f"- 「{quote(test.set_index('row_id').loc[row.row_id,'text'])}」（row_id {row.row_id}，参考 {label[row.label]}，{row.category}）。{row.reason}"
          for row in bert_full_review.loc[bert_full_review.row_id.isin([1686,3769,773,3770,6623])].itertuples()],
        "",
        f"**上限敏感性分析（推测）**。假设这 {ceiling_counts['疑似标签错误']} 条确为错标，只在补充分析中排除，保留其余 {ceilings['estimate'][0]['remaining_rows']:,} 条。Macro-F1 为 {near_ceiling}。因为排除对象本来就是三个模型的共同错例，分数上升并不能单独证实标签错误，也不能据此估计固定模型上限。主表仍用原始标签和全部 {len(test):,} 条样本。{link('11_ceiling_estimate')}",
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
        text.append(f"- {title}。TF-IDF Macro-F1 变化 {da:+.4f}，BERT 三种子均值变化 {db:+.4f}；"
                    f"BERT 两侧种子标准差分别为 {exp.loc[left,'bert_sd']:.4f} 和 {exp.loc[right,'bert_sd']:.4f}。")
    text.extend([
        "",
        f"规范化重复的多出行占 {float(quality.loc['normalized_duplicate','extra_rows'])/int(about.total):.1%}，"
        f"冲突行占 {float(quality.loc['label_conflict','rows'])/int(about.total):.1%}。"
        f"没有无意义评论或超短评论，最短 {min_length} 字，原数据可能已做过长度筛选。清洗前后的分数变化和不同种子带来的波动处在相近量级。"
        f"BERT V1 与 V2 的均值差超过 V1 自身的一个标准差，所以不能逐项用“一倍标准差”判断显著性。"
        f"用三个种子的正类概率均值（阈值 0.5）生成各版本预测后，相邻版本的三个配对区间都覆盖 0。"
        f"TF-IDF 的相邻版本配对区间也都覆盖 0。{link('07_bert_version_bootstrap')}、{link('07_data_paired_bootstrap')}。",
        "",
        f"这批数据上，清洗的主要价值是保证评测可信：按规范化键分组切分，并清理冲突组后，训练与验证、测试键的交集都为零。本次没有观测到稳定的分数提升。",
        "",
        f"**标签质量可能限制了当前评分。** 三个模型共有 {ceilings['all_wrong']} 条错例，其中 {ceiling_counts['疑似标签错误']} 条疑似标签错误、{ceiling_counts['标签标准不一致']} 条存在标注口径问题。"
        f"排除前一类后的描述性结果约为 0.92，提示即使模型能力更强，固定参考标签也可能压低测得的分数。"
        f"这批证据没有建立 0.90 或其他数值的硬上限。后续需独立复标并增加外部测试，才能量化标签噪声对模型比较的影响。{link('11_all_wrong_review')}、{link('11_ceiling_estimate')}。",
        "",
        "### 复现方式",
        "",
        "按 [REPRODUCE.md](../REPRODUCE.md) 在 Slurm 复现。种子、切分与超参数见 [config.yaml](../configs/config.yaml)。",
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
