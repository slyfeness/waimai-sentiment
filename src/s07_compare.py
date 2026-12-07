import time
import argparse

import numpy as np
import pandas as pd

from common import CONFIG, FIGURES, LOGS, PREDS, ROOT, TABLES, VERSIONS, assert_test_untouched, bootstrap_ci, compute_metrics, get_split, load_json, log_step, paired_bootstrap_diff, read_csv, setup_chinese_font, table


def prediction(path, test):
    frame=read_csv(path)
    if not frame[["row_id","label"]].equals(test[["row_id","label"]]):
        raise ValueError(f"Prediction rows or labels do not match test.csv: {path}")
    return frame


def model_pairs(test, tfidf_path):
    y=test.label.to_numpy()
    baseline=prediction(tfidf_path,test).pred.to_numpy()
    baseline_f1=compute_metrics(y,baseline)["macro_f1"]
    rows=[]
    for seed in CONFIG["bert_seeds"]:
        pred=prediction(PREDS/f"bert_v3_s{seed}.csv",test).pred.to_numpy()
        run=load_json(LOGS/f"bert_v3_s{seed}.json")
        score=compute_metrics(y,pred)["macro_f1"]
        lo,hi=paired_bootstrap_diff(y,pred,baseline)
        rows.append({"comparison":f"BERT V3 seed {seed} − TF-IDF V3", "seed":str(seed),
                     "bert_macro_f1":score,"tfidf_macro_f1":baseline_f1,"difference":score-baseline_f1,
                     "paired_ci_low":lo,"paired_ci_high":hi,
                     "interpretation":"差异不显著" if lo<=0<=hi else ("BERT 更高" if lo>0 else "TF-IDF 更高"),
                     "bert_train_seconds":run["train_seconds"],"bert_inference_seconds":run["inference_seconds"]})
    return rows


def verify_round1():
    assert_test_untouched()
    test=get_split("test")
    source=ROOT/"revision2/round1"
    old=read_csv(source/"tables/05_tfidf_results.csv").set_index("version")
    assert float(old.loc["v3","c"])==4
    rows=model_pairs(test,source/"preds/tfidf_v3.csv")
    reference=np.array([[-.0030,-.0160,.0097],[.0069,-.0060,.0210],[.0086,-.0038,.0209]])
    values=np.array([[r["difference"],r["paired_ci_low"],r["paired_ci_high"]] for r in rows])
    if np.max(np.abs(values-reference))>.002:
        raise ValueError(f"Round 1 references differ: {values.tolist()}")
    table("07_exp2_round1_check",rows)
    print("Round 1 reference check passed:",values.tolist())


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
    runs={v:[load_json(LOGS/f"bert_{v}_s{seed}.json") for seed in CONFIG["bert_seeds"]] for v in VERSIONS}
    frames={v:[prediction(PREDS/f"bert_{v}_s{seed}.csv",test) for seed in CONFIG["bert_seeds"]] for v in VERSIONS}
    scores={v:[compute_metrics(y, p.pred)["macro_f1"] for p in frames[v]] for v in VERSIONS}
    v2_mean=np.mean(scores["v2"])
    exp=[]
    for v in VERSIONS:
        mean=float(np.mean(scores[v]))
        sd=float(np.std(scores[v],ddof=1))
        exp.append({"version":v,"training_rows":int(train_counts.loc[v,"rows"]),
                    "tfidf_macro_f1":float(tfidf.loc[v,"test_macro_f1"]),
                    "bert_mean":mean,"bert_sd":sd,"bert_successful_seeds":len(scores[v]),
                    "bert_min":min(scores[v]),"bert_max":max(scores[v]),
                    "bert_vs_v2_mean_div_version_sd":(mean-v2_mean)/sd if sd else None})
    table("07_exp1_data_versions",exp)
    table("06_bert_runs",[{"version":x["version"],"seed":x["seed"],"device":x["device"],
                           "best_epoch":x["best_epoch"],"val_macro_f1":x["val_macro_f1"],
                           "test_macro_f1":x["metrics"]["macro_f1"],"test_accuracy":x["metrics"]["accuracy"],
                           "train_seconds":x["train_seconds"],"inference_seconds":x["inference_seconds"]}
                          for v in VERSIONS for x in runs[v]])

    fig,ax=plt.subplots()
    ax.plot(VERSIONS,[x["tfidf_macro_f1"] for x in exp],"o-",label="TF-IDF")
    ax.errorbar(VERSIONS,[x["bert_mean"] for x in exp],yerr=[x["bert_sd"] for x in exp],
                fmt="s-",capsize=4,label="BERT 种子均值 ± 标准差")
    ax.set(ylabel="测试 Macro-F1",title="训练数据版本对比")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES/"07_exp1_data_versions.png")
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4))
    stages=["V0 原始","V1 去重","V2 去冲突/无意义","V3 Cleanlab","V3 换 BERT"]
    a=[x["tfidf_macro_f1"] for x in exp]
    b=[x["bert_mean"] for x in exp]
    ax.plot(range(4),a,"o-",label="TF-IDF")
    ax.errorbar(range(4),b,yerr=[x["bert_sd"] for x in exp],fmt="s-",capsize=4,label="BERT 三种子均值")
    for i,v in enumerate(VERSIONS):
        ax.scatter(i+np.linspace(-.12,.12,len(scores[v])),scores[v],s=20,color="#bb6000",
                   label="BERT 单种子" if i==0 else None,zorder=4)
    ax.plot([3,4],[a[-1],b[-1]],"D--",color="#5f565f",label="V3 更换模型")
    ax.set_xticks(range(5),stages)
    ax.tick_params(axis="x",rotation=14)
    ax.set(ylabel="测试 Macro-F1",title="从数据处理到模型更换（误差棒为 3 种子标准差）")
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

    models=[("BERT V3 seed 42（错误分析所用）","bert_v3_s42",frames["v3"][0].pred.to_numpy()),
            ("TF-IDF V3","tfidf_v3",prediction(PREDS/"tfidf_v3.csv",test).pred.to_numpy()),
            ("Qwen3.5-9B 零样本","llm_zeroshot",prediction(PREDS/"llm_zeroshot.csv",test).pred.to_numpy()),
            ("多数类基线","majority",np.full_like(y,majority))]
    aggregate={"model":"BERT V3（3 种子均值 ± 标准差）","macro_ci_low":None,"macro_ci_high":None,"invalid_outputs":0}
    metrics=[compute_metrics(y,p.pred) for p in frames["v3"]]
    for key,values in {"test_accuracy":[m["accuracy"] for m in metrics],"test_macro_f1":[m["macro_f1"] for m in metrics],
                        "positive_f1":[m["classes"]["1"]["f1"] for m in metrics],
                        "negative_f1":[m["classes"]["0"]["f1"] for m in metrics]}.items():
        aggregate[key]=f"{np.mean(values):.6f} ± {np.std(values,ddof=1):.6f}"
    aggregate["invalid_outputs"]=sum(int((p.pred==-1).sum()) for p in frames["v3"])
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
            ax.text(j,i,str(mat[i,j]),ha="center",va="center",color="white" if mat[i,j]>mat.max()/2 else "black")
        ax.set(xlabel="预测",ylabel="真实",title=f"{name} 混淆矩阵")
        fig.tight_layout()
        fig.savefig(FIGURES/f"07_confusion_{key}.png")
        plt.close(fig)
    table("07_main_results",pd.DataFrame([aggregate,*rows],columns=list(rows[0])).fillna(""))

    paired=[]
    bert_paired=[]
    ensemble={v:(np.mean([p.prob_pos.to_numpy(dtype=float) for p in frames[v]],axis=0)>=.5).astype(int)
              for v in VERSIONS}
    for l,r in zip(VERSIONS[1:],VERSIONS):
        a0,b0=(prediction(PREDS/f"tfidf_{i}.csv",test).pred.to_numpy() for i in (l,r))
        low,high=paired_bootstrap_diff(y,a0,b0)
        paired.append({"comparison":f"TF-IDF {l} − {r}","difference":float(tfidf.loc[l,"test_macro_f1"]-tfidf.loc[r,"test_macro_f1"]),"ci_low":low,"ci_high":high})
        p,q=ensemble[l],ensemble[r]
        low,high=paired_bootstrap_diff(y,p,q)
        f1_p,f1_q=(compute_metrics(y,pred)["macro_f1"] for pred in (p,q))
        bert_paired.append({"comparison":f"BERT 概率均值 {l} − {r}","left_macro_f1":f1_p,"right_macro_f1":f1_q,
                            "difference":f1_p-f1_q,"ci_low":low,"ci_high":high})
    table("07_data_paired_bootstrap",paired)
    table("07_bert_version_bootstrap",bert_paired)

    pairs=model_pairs(test,PREDS/"tfidf_v3.csv")
    mean={key:float(np.mean([r[key] for r in pairs])) for key in
          ("bert_macro_f1","tfidf_macro_f1","difference","bert_train_seconds","bert_inference_seconds")}
    pairs.append({"comparison":"三种子差值均值","seed":"mean",**mean,"paired_ci_low":None,
                  "paired_ci_high":None,"interpretation":"描述性均值"})
    for row in pairs:
        for field in ("train_seconds","inference_seconds"):
            row[f"tfidf_{field}"]=float(tfidf.loc["v3",field])
    table("07_exp2_models",pd.DataFrame(pairs).fillna(""))
    log_step("7（第 2 轮）",started,"- 复用 12 份 BERT 和 1 份 Qwen 冻结预测。主结果报告 BERT 三种子均值与样本标准差，另列 seed 42 用于错例分析。")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check-round1",action="store_true")
    args=parser.parse_args()
    if args.check_round1:
        verify_round1()
    else:
        main()

