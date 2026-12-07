import argparse
import time

import pandas as pd

from common import PREDS, ROOT, TABLES, assert_test_untouched, get_split, log_step, read_csv, table

CATEGORIES=("反讽","正负混合","否定","疑似标签错误","信息不足/超短","其他")


def build():
    true=get_split("test")
    cols=["row_id","text","label","pred","prob_pos"]
    bert=read_csv(PREDS/"bert_v3_s42.csv")[cols]
    tfidf=read_csv(PREDS/"tfidf_v3.csv")[cols]
    assert bert[["row_id","text","label"]].equals(true[["row_id","text","label"]])
    assert tfidf[["row_id","text","label"]].equals(bert[["row_id","text","label"]])
    error=bert.loc[bert.pred.ne(bert.label)].copy()
    error["confidence"]=(error.pred*error.prob_pos+(1-error.pred)*(1-error.prob_pos))
    error["candidate_negation"]=error.text.str.contains("不|没|别|无|非|未")
    error["candidate_mixed"]=error.text.str.contains("但是|不过|可惜|就是|只是|然而|但")
    error=error.sort_values(["confidence","row_id"],ascending=[False,True]).reset_index(drop=True)
    error.insert(0,"review_rank",range(1,len(error)+1))
    table("09_errors_bert",error)
    pairs=bert.merge(tfidf[["row_id","pred","prob_pos"]],on="row_id",suffixes=("_bert","_tfidf"),validate="one_to_one")
    masks=(pairs.pred_bert.eq(pairs.label),pairs.pred_tfidf.eq(pairs.label))
    examples=[]
    summary=[]
    for a,b,kind in [(True,False,"TF-IDF 错、BERT 对"),(False,True,"TF-IDF 对、BERT 错")]:
        group=pairs.loc[masks[0].eq(a) & masks[1].eq(b)]
        summary.append({"direction":kind,"rows":len(group)})
        examples.extend({"direction":kind,**r} for r in group.head(3).to_dict("records"))
    table("09_tfidf_vs_bert_counts",summary)
    table("09_tfidf_vs_bert",examples)
    return error


def main():
    assert_test_untouched()
    started=time.monotonic()
    parser=argparse.ArgumentParser()
    parser.add_argument("--extract",action="store_true")
    args=parser.parse_args()
    error=build()
    if args.extract:
        print(f"errors_for_review={len(error)}",flush=True)
        return
    read=error.head(150)
    reviews=pd.read_csv(ROOT/"src/bert_error_review.tsv",sep="\t",header=None,names=["review_rank","row_id","category","reason"])
    joined=read.merge(reviews,on=["review_rank","row_id"],validate="one_to_one")
    assert len(joined)==len(read)==len(reviews)
    assert set(joined.category.str.split("、").explode())<=set(CATEGORIES)
    table("09_errors_labeled",joined)
    counts=joined.category.str.split("、").explode().value_counts()
    rows=[{"category":name,"count":int(counts.get(name,0)),
           "reviewed":len(joined),"fraction":counts.get(name,0)/len(joined) if len(joined) else 0}
          for name in CATEGORIES]
    table("09_error_categories",rows)
    log_step(9,started,f"- V3 seed 42 测试误判 {len(error)} 条，逐条阅读 {len(joined)} 条；执行正负混合、否定等多标签分析。测试参考标签未修改。")


if __name__=="__main__":
    main()
