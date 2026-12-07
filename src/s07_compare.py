import time

import numpy as np
import pandas as pd

from common import CONFIG, FIGURES, LOGS, PREDS, TABLES, VERSIONS, assert_test_untouched, bootstrap_ci, compute_metrics, get_split, load_json, log_step, paired_bootstrap_diff, read_csv, setup_chinese_font, table


def main():
    started=time.monotonic()
    assert_test_untouched()
    setup_chinese_font()
    import matplotlib.pyplot as plt
    tfidf=read_csv(TABLES/"05_tfidf_results.csv").set_index("version")
    test=get_split("test")
    train_counts=read_csv(TABLES/"03_split_summary.csv").set_index("version")
    y=test.label.to_numpy()
    majority=int(get_split("v2").label.mode().iloc[0])
    runs={}
    missing=[]
    for v in VERSIONS:
        runs[v]=[]
        for seed in CONFIG["bert_seeds"]:
            path=LOGS/f"bert_{v}_s{seed}.json"
            if path.is_file():
                runs[v].append(load_json(path))
            else:
                missing.append(f"{v}/{seed}")
    exp=[]
    for v in VERSIONS:
        scores=[x["metrics"]["macro_f1"] for x in runs[v]]
        exp.append({"version":v,"training_rows":int(train_counts.loc[v,"rows"]),
                    "tfidf_macro_f1":float(tfidf.loc[v,"test_macro_f1"]),
                    "bert_mean":float(np.mean(scores)) if scores else None,
                    "bert_sd":float(np.std(scores,ddof=1)) if len(scores)>1 else None,"bert_successful_seeds":len(scores)})
    table("07_exp1_data_versions",exp)
    table("06_bert_runs",[{"version":x["version"],"seed":x["seed"],"device":x["device"],
                           "best_epoch":x["best_epoch"],"val_macro_f1":x["val_macro_f1"],
                           "test_macro_f1":x["metrics"]["macro_f1"],"test_accuracy":x["metrics"]["accuracy"],
                           "train_seconds":x["train_seconds"],"inference_seconds":x["inference_seconds"]}
                          for v in VERSIONS for x in runs[v]])
    fig,ax=plt.subplots()
    ax.plot(VERSIONS,[x["tfidf_macro_f1"] for x in exp],"o-",label="TF-IDF")
    ax.errorbar(VERSIONS,[x["bert_mean"] or np.nan for x in exp],
                yerr=[x["bert_sd"] or 0 for x in exp],fmt="s-",label="BERT 种子均值 ± 标准差")
    ax.set(ylabel="测试 Macro-F1",title="训练数据版本对比")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES/"07_exp1_data_versions.png")
    plt.close(fig)
    last=exp[-1]
    fig,ax=plt.subplots(figsize=(8,4))
    stages=["V0 原始","V1 去重","V2 去冲突/无意义","V3 Cleanlab","V3 换 BERT"]
    a=[x["tfidf_macro_f1"] for x in exp]
    b=[x["bert_mean"] or np.nan for x in exp]
    ax.plot(range(4),a,"o-",label="TF-IDF")
    ax.plot(range(4),b,"s-",label="BERT 三种子均值")
    if last["bert_mean"] is not None:
        ax.plot([3,4],[a[-1],b[-1]],"D--",color="#5f565f",label="V3 更换模型")
    ax.set_xticks(range(5),stages)
    ax.tick_params(axis="x",rotation=14)
    ax.set(ylabel="测试 Macro-F1",title="从数据处理到模型更换")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES/"10_data_to_intelligence.png")
    plt.close(fig)
    fig,ax=plt.subplots()
    for v in VERSIONS:
        for run in runs[v]:
            ax.plot([x["epoch"] for x in run["history"]],[x["val_macro_f1"] for x in run["history"]],
                    marker="o",label=f"{v}/{run['seed']}")
    ax.set(xticks=range(1,CONFIG["bert"]["epochs"]+1),xlabel="训练轮次",ylabel="验证 Macro-F1",title="BERT 验证曲线")
    ax.legend(ncol=3,fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES/"06_bert_curves.png")
    plt.close(fig)

    def read_prediction(filename):
        p=read_csv(PREDS/filename)
        assert p[["row_id","label"]].equals(test[["row_id","label"]]), filename
        return p.pred.to_numpy()
    models=[]
    selected="bert_v3_s42"
    for name, key in [("BERT V3（seed 42）",selected),("TF-IDF V3","tfidf_v3"),("Qwen3.5-9B 零样本","llm_zeroshot")]:
        p=PREDS/f"{key}.csv"
        if p.is_file():
            models.append((name,key,read_prediction(p.name)))
    models.append(("多数类基线","majority",np.full_like(y,majority)))
    rows=[]
    for name,key,pred in models:
        mt=compute_metrics(y,pred)
        lo,hi=bootstrap_ci(y,pred)
        rows.append({"model":name,"test_accuracy":mt["accuracy"],"test_macro_f1":mt["macro_f1"],
                     "macro_ci_low":lo,"macro_ci_high":hi,"positive_f1":mt["classes"]["1"]["f1"],
                     "negative_f1":mt["classes"]["0"]["f1"],"invalid_outputs":int((pred==-1).sum())})
        table(f"07_per_class_{key}",[{"label":i,**metric} for i,metric in mt["classes"].items()])
        fig,ax=plt.subplots()
        mat=np.array(mt["confusion"])
        ax.imshow(mat,cmap="Blues",aspect="auto")
        ax.set_xticks(range(len(mt["prediction_labels"])),["负向","正向","无效"][:mat.shape[1]])
        ax.set_yticks([0,1],["负向","正向"])
        for i,j in np.ndindex(mat.shape):
            ax.text(j,i,str(mat[i,j]),ha="center",va="center",
                    color="white" if mat[i,j]>mat.max()/2 else "black")
        ax.set(xlabel="预测",ylabel="真实",title=f"{name} 混淆矩阵")
        fig.tight_layout()
        fig.savefig(FIGURES/f"07_confusion_{key}.png")
        plt.close(fig)
    table("07_main_results",rows)

    paired=[]
    for l,r in [("v1","v0"),("v2","v1"),("v3","v2")]:
        a0,b0=(read_prediction(f"tfidf_{i}.csv") for i in (l,r))
        low,high=paired_bootstrap_diff(y,a0,b0)
        paired.append({"comparison":f"TF-IDF {l} − {r}","difference":float(tfidf.loc[l,"test_macro_f1"]-tfidf.loc[r,"test_macro_f1"]),"ci_low":low,"ci_high":high})
    table("07_data_paired_bootstrap",paired)
    if (PREDS/f"{selected}.csv").is_file():
        pred=read_prediction(f"{selected}.csv")
        lo,hi=paired_bootstrap_diff(y,pred,read_prediction("tfidf_v3.csv"))
        chosen=load_json(LOGS/f"{selected}.json")
        table("07_exp2_models",[{
            "comparison":"BERT V3 seed 42 − TF-IDF V3",
            "bert_seed42_macro_f1":chosen["metrics"]["macro_f1"],
            "tfidf_macro_f1":float(tfidf.loc["v3","test_macro_f1"]),
            "difference":chosen["metrics"]["macro_f1"]-float(tfidf.loc["v3","test_macro_f1"]),
            "paired_ci_low":lo,"paired_ci_high":hi,"interpretation":"差异不显著" if lo<=0<=hi else ("BERT 更高" if lo>0 else "TF-IDF 更高"),
            "tfidf_train_seconds":float(tfidf.loc["v3","train_seconds"]),
            "bert_train_seconds":chosen["train_seconds"],
            "tfidf_inference_seconds":float(tfidf.loc["v3","inference_seconds"]),
            "bert_inference_seconds":chosen["inference_seconds"]}])
    log_step(6,started,f"- BERT 实验完成 {sum(map(len,runs.values()))} 次，失败或缺失 {missing}。每次只用一张 A800，最终 checkpoint 由验证集选择。")
    log_step(7,started,"- 主结果采用预先指定的 V3 seed 42 与基线做同测试样本配对 bootstrap，V0–V3 的 BERT 跨种子结果单独汇报。")


if __name__=="__main__":
    main()
