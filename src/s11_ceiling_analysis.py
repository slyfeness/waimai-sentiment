import argparse
import itertools
import time

import numpy as np
import pandas as pd

from common import CONFIG, FIGURES, LOGS, PREDS, ROOT, assert_test_untouched, compute_metrics, get_split, log_step, save_json, setup_chinese_font, table
from s07_compare import prediction


CATEGORIES=("疑似标签错误","标签标准不一致","真难例","信息不足")
BASE_MODELS={"BERT V3 seed 42":"bert_v3_s42","TF-IDF V3":"tfidf_v3","Qwen3.5-9B":"llm_zeroshot"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--extract",action="store_true",help="Export full comments to the server-only review queue")
    args=parser.parse_args()
    start=time.monotonic()
    assert_test_untouched()
    test=get_split("test")
    y=test.label.to_numpy()
    predictions={name:prediction(PREDS/f"{file}.csv",test).pred.to_numpy()
                 for name,file in BASE_MODELS.items()}
    labels=list(predictions)
    wrong=np.stack([p!=y for p in predictions.values()])
    all_wrong=wrong.all(axis=0)
    bert_all_wrong=np.logical_and.reduce([prediction(PREDS/f"bert_v3_s{s}.csv",test).pred.to_numpy()!=y
                                         for s in CONFIG["bert_seeds"]])
    strict=bert_all_wrong & wrong[1] & wrong[2]
    if args.extract:
        private=test.loc[all_wrong,["row_id","label","text"]].copy()
        private.to_csv(ROOT/"revision2/all_wrong_for_review.csv",index=False)
        print(f"共同错例 {all_wrong.sum()} 条；BERT 三种子都错的严格口径 {strict.sum()} 条。")
        return

    audit=pd.read_csv(ROOT/"src/all_wrong_review.tsv",sep="\t",keep_default_na=False)
    assert list(audit.columns)==["row_id","category","reason"]
    assert audit.row_id.is_unique and set(audit.row_id)==set(test.loc[all_wrong,"row_id"])
    assert set(audit.category)<=set(CATEGORIES) and audit.reason.str.strip().ne("").all()
    reviewed=test.loc[all_wrong,["row_id","label"]].merge(audit,on="row_id",validate="one_to_one",sort=False)
    table("11_all_wrong_review",reviewed)
    counts={kind:int(reviewed.category.eq(kind).sum()) for kind in CATEGORIES}
    table("11_all_wrong_categories",[{"category":k,"rows":v,"fraction":v/len(reviewed)} for k,v in counts.items()])

    rows=[]
    for n_wrong in (3,2,1,0):
        for group in itertools.combinations(range(len(labels)),n_wrong):
            mask=np.all(wrong==np.isin(np.arange(len(labels)),group)[:,None],axis=0)
            names="、".join(labels[i] for i in group)
            row_name=names+" 错" if names else "三个都对"
            rows.append({"group":row_name,"number_wrong":n_wrong,"rows":int(mask.sum()),"fraction":float(mask.mean()),"partition":True})
    assert sum(r["rows"] for r in rows)==len(test) and rows[0]["rows"]==all_wrong.sum()
    rows.append({"group":"BERT V3 三种子全错且 TF-IDF V3、Qwen3.5-9B 同错",
                 "number_wrong":3,"rows":int(strict.sum()),"fraction":float(strict.mean()),"partition":False})
    table("11_error_overlap",rows)

    drop_ids=set(reviewed.loc[reviewed.category.eq("疑似标签错误"),"row_id"])
    keep=~test.row_id.isin(drop_ids).to_numpy()
    estimates=[{"model":name,"full_rows":len(test),"excluded_suspected_rows":len(drop_ids),
                "remaining_rows":int(keep.sum()),"official_macro_f1":compute_metrics(y,pred)["macro_f1"],
                "macro_f1_after_exclusion_sensitivity_only":compute_metrics(y[keep],pred[keep])["macro_f1"]}
               for name,pred in predictions.items()]
    table("11_ceiling_estimate",estimates)
    old=prediction(ROOT/"revision2/round1/preds/tfidf_v3.csv",test)
    round1_all_wrong=int((wrong[0] & (old.pred.to_numpy()!=y) & wrong[2]).sum())
    save_json(LOGS/"11_ceiling_summary.json",{"test_rows":len(test),"all_wrong":int(all_wrong.sum()),
              "strict_all_wrong":int(strict.sum()),"round1_all_wrong":round1_all_wrong,
              "categories":counts,"estimate":estimates})

    setup_chinese_font()
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(figsize=(8,5))
    bar_rows=rows[:-1][::-1]
    names=[row["group"].replace("BERT V3 seed 42","BERT").replace("TF-IDF V3","TF-IDF").replace("Qwen3.5-9B","Qwen") for row in bar_rows]
    bars=ax.barh(names,[r["rows"] for r in bar_rows],color=["#a55b28" if r["number_wrong"]==3 else "#4e7896" for r in bar_rows])
    ax.bar_label(bars,padding=3)
    ax.set(xlabel="固定测试集样本数",title="三模型测试错例交集（BERT 使用 seed 42）")
    ax.margins(x=.08)
    fig.tight_layout()
    fig.savefig(FIGURES/"11_error_overlap.png")
    plt.close(fig)
    log_step("11（第 2 轮）",start,f"- 继承 BERT/Qwen 预测，共同错例 {len(reviewed)} 条都已逐条记录。仅做排除疑似错标的描述性估计。")


if __name__=="__main__":
    main()

