import math
import time

from cleanlab.filter import find_label_issues
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common import CONFIG, DATA, LOGS, SEED, TABLES, TRAIN_FILES, assert_test_untouched, dedup_key, get_split, load_json, log_step, save_json, table
from s03_build_splits import summary
from s05_baseline_tfidf import make_model


def main():
    assert_test_untouched()
    start=time.monotonic()
    train=get_split("v2")
    baseline=pd.read_csv(TABLES/"05_tfidf_results.csv")
    c=float(baseline.loc[baseline.version.eq("v2"),"c"].iloc[0])
    conf=CONFIG["cleanlab"]
    folds=StratifiedKFold(n_splits=conf["n_folds"],shuffle=True,random_state=SEED)
    probs=cross_val_predict(make_model(c),train.text,train.label,cv=folds,method="predict_proba",n_jobs=1)
    issues=find_label_issues(train.label.to_numpy(),probs,filter_by=conf["filter_by"],
                             return_indices_ranked_by="self_confidence",n_jobs=1)
    flagged=len(issues)
    cap=flagged if flagged/len(train)<=conf["max_flagged_rate"] else math.floor(len(train)*conf["capped_removal_rate"])
    report=train.iloc[issues][["row_id","text","label"]].copy()
    report["model_label"]=probs[issues].argmax(axis=1)
    report["given_label_confidence"]=probs[issues,train.label.to_numpy()[issues]]
    report["rank"]=np.arange(1,flagged+1)
    report["removed"]=report["rank"].le(cap)
    table("05b_cleanlab_issues",report)
    kept=train.drop(train.index[issues[:cap]])
    kept.to_csv(DATA/"processed"/TRAIN_FILES["v3"],index=False)
    manifest=load_json(DATA/"processed/split_manifest.json")
    new=summary("v3",kept)
    manifest["sets"]["v3"]=new
    keys=set(kept.text.map(dedup_key))
    for name in ("val","test"):
        overlap=len(keys&set(get_split(name).text.map(dedup_key)))
        assert overlap==0, name
        manifest["key_overlap"][f"v3:{name}"]=overlap
    save_json(DATA/"processed/split_manifest.json",manifest)
    original=pd.read_csv(TABLES/"03_split_summary.csv")
    table("03_split_summary",pd.concat([original.loc[~original.version.eq("v3")],pd.DataFrame([new])],ignore_index=True))
    result={"train_v2":len(train),"flagged":flagged,"flagged_fraction":flagged/len(train),"removed":cap,
            "train_v3":len(kept),"folds":conf["n_folds"]}
    save_json(LOGS/"05b_summary.json",result)
    assert_test_untouched()
    log_step("5b",start,f"- 仅在 V2 训练内部进行 {conf['n_folds']} 折样本外评分，疑似 {flagged} 条，实际删除 {cap} 条。验证集和测试集保持。 Top 50 另做逐条审阅。")


if __name__=="__main__":
    main()
