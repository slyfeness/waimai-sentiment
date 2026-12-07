import time

from sklearn.model_selection import train_test_split

from common import CONFIG, DATA, TABLES, SEED, assert_test_untouched, compute_metrics, dedup_key, log_step, read_csv, table
from s05_baseline_tfidf import make_model


def main():
    assert_test_untouched()
    start=time.monotonic()
    raw=read_csv(DATA/"raw/waimai_raw.csv")
    ratios=CONFIG["split"]
    train_val,test=train_test_split(raw,test_size=ratios["test"],stratify=raw.label,random_state=SEED)
    train,val=train_test_split(train_val,test_size=ratios["val"]/(ratios["train"]+ratios["val"]),
                               stratify=train_val.label,random_state=SEED)
    scores=[]
    for c in CONFIG["tfidf"]["C_grid"]:
        m=make_model(c).fit(train.text,train.label)
        scores.append((compute_metrics(val.label,m.predict(val.text))["macro_f1"],c))
    c=max(scores,key=lambda x:x[0])[1]
    fit=make_model(c).fit(train.text,train.label)
    pred=fit.predict(test.text)
    seen=test.text.map(dedup_key).isin(set(train.text.map(dedup_key))).to_numpy()
    regular=read_csv(TABLES/"05_tfidf_results.csv").set_index("version")
    rows=[{"set":"泄漏切分全体","rows":len(test),"seen_fraction":float(seen.mean()),"macro_f1":compute_metrics(test.label,pred)["macro_f1"]}]
    for group,mask in [("见过",seen),("没见过",~seen)]:
        rows.append({"set":group,"rows":int(mask.sum()),"seen_fraction":None,
                     "macro_f1":compute_metrics(test.label.to_numpy()[mask],pred[mask])["macro_f1"] if mask.any() else None})
    rows.append({"set":"正规切分 V2 测试集","rows":len(read_csv(DATA/"processed/test.csv")),"seen_fraction":0.0,
                 "macro_f1":float(regular.loc["v2","test_macro_f1"])})
    table("07_leakage_demo",rows)
    log_step("7 泄漏演示",start,f"- 单独在未去重数据上分层随机切分，独立测试集 {len(test)} 条中 {int(seen.sum())} 条的规范化键在训练集出现。与主实验使用不同测试集。")


if __name__=="__main__":
    main()
