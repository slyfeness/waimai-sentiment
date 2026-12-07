import argparse
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import CONFIG, LOGS, PREDS, SEED, TABLES, assert_test_untouched, bootstrap_ci, compute_metrics, get_split, log_step, normalize_text, save_json, table


def make_model(c, word=False):
    t=CONFIG["tfidf"]
    kwargs={"analyzer":t["analyzer"],"ngram_range":tuple(t["ngram_range"]),"min_df":t["min_df"],
            "sublinear_tf":t["sublinear_tf"],"preprocessor":normalize_text}
    if word:
        import jieba
        kwargs.update(analyzer="word",ngram_range=(1,2),tokenizer=jieba.lcut,token_pattern=None)
    return make_pipeline(TfidfVectorizer(**kwargs),
                         LogisticRegression(C=c,class_weight=t["class_weight"],max_iter=t["max_iter"],
                                            random_state=SEED))


def run(version, word=False):
    train,val,test=get_split(version),get_split("val"),get_split("test")
    grid=[]
    for c in CONFIG["tfidf"]["C_grid"]:
        model=make_model(c,word)
        model.fit(train.text,train.label)
        score=compute_metrics(val.label,model.predict(val.text))["macro_f1"]
        grid.append({"c":c,"val_macro_f1":score})
    best=max(grid,key=lambda row:row["val_macro_f1"])
    start=time.monotonic()
    model=make_model(best["c"],word)
    model.fit(train.text,train.label)
    train_seconds=time.monotonic()-start
    start=time.monotonic()
    prob=model.predict_proba(test.text)
    pred=model.classes_[np.argmax(prob,axis=1)]
    inference_seconds=time.monotonic()-start
    metrics=compute_metrics(test.label,pred)
    lo,hi=bootstrap_ci(test.label,pred)
    name=version if not word else version+"_word"
    test[["row_id","text","label"]].assign(pred=pred,prob_pos=prob[:,1]).to_csv(PREDS/f"tfidf_{name}.csv",index=False)
    save_json(LOGS/f"tfidf_{name}.json",{"grid":grid,"metrics":metrics,"test_md5_verified":True})
    return {"version":name,"training_rows":len(train),**best,"test_accuracy":metrics["accuracy"],
            "test_macro_f1":metrics["macro_f1"],"macro_ci_low":lo,"macro_ci_high":hi,
            "negative_f1":metrics["classes"]["0"]["f1"],"positive_f1":metrics["classes"]["1"]["f1"],
            "train_seconds":train_seconds,"inference_seconds":inference_seconds}


def main():
    assert_test_untouched()
    start=time.monotonic()
    parser=argparse.ArgumentParser()
    parser.add_argument("--versions",nargs="+",choices=["v0","v1","v2","v3"],required=True)
    args=parser.parse_args()
    rows=[]
    for version in args.versions:
        rows.append(run(version))
        if version=="v2":
            rows.append(run(version,word=True))
    results=pd.DataFrame(rows)
    path=TABLES/"05_tfidf_results.csv"
    if path.exists():
        old=pd.read_csv(path)
        results=pd.concat([old.loc[~old.version.isin(results.version)],results],ignore_index=True)
    table("05_tfidf_results",results)
    log_step(5,start,f"- 已运行 {', '.join(args.versions)}，按验证集 Macro-F1 选 C，固定 C 后在对应训练集重训一次；测试集 MD5 核验通过。")


if __name__=="__main__":
    main()
