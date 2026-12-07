import time

from sklearn.model_selection import train_test_split

from common import CONFIG, DATA, LOGS, TABLES, SEED, assert_test_untouched, compute_metrics, dedup_key, log_step, read_csv, save_json, table
from s05_baseline_tfidf import make_model


def main():
    assert_test_untouched()
    start=time.monotonic()
    raw=read_csv(DATA/"raw/waimai_raw.csv")
    ratios=CONFIG["split"]
    train_val,test=train_test_split(raw,test_size=ratios["test"],stratify=raw.label,random_state=SEED)
    train,val=train_test_split(train_val,test_size=ratios["val"]/(ratios["train"]+ratios["val"]),
                               stratify=train_val.label,random_state=SEED)
    keys=train.text.map(dedup_key)
    labels_by_key=train.assign(group_key=keys).groupby("group_key").label.agg(list)
    test_keys=test.text.map(dedup_key)
    seen=test_keys.isin(labels_by_key.index).to_numpy()
    old_c=4
    selected_c=max(CONFIG["tfidf"]["C_grid"],key=lambda c:compute_metrics(
        val.label,make_model(c).fit(train.text,train.label).predict(val.text))["macro_f1"])
    pred=make_model(selected_c).fit(train.text,train.label).predict(test.text)
    old_pred=(pred if selected_c==old_c else make_model(old_c).fit(train.text,train.label).predict(test.text))
    details=[]
    for row,key,was_seen,new_label,old_label in zip(test.itertuples(),test_keys,seen,pred,old_pred):
        if not was_seen:
            continue
        seen_labels=labels_by_key.loc[key]
        count_same=seen_labels.count(row.label)
        count_opposite=len(seen_labels)-count_same
        relation="同标签与反标签均见过" if count_same and count_opposite else ("只见过相同标签" if count_same else "只见过相反标签")
        details.append({"row_id":row.row_id,"test_label":row.label,"same_label_train_rows":count_same,
                        "opposite_label_train_rows":count_opposite,"relation":relation,
                        "original_c4_prediction":old_label,"expanded_grid_prediction":new_label})
    table("07_leakage_seen_detail",details)
    regular=read_csv(TABLES/"05_tfidf_results.csv").set_index("version")
    rows=[{"set":"泄漏切分全体","rows":len(test),"seen_fraction":float(seen.mean()),"macro_f1":compute_metrics(test.label,pred)["macro_f1"],"selected_c":selected_c}]
    for group,mask in [("见过",seen),("没见过",~seen)]:
        rows.append({"set":group,"rows":int(mask.sum()),"seen_fraction":None,
                     "macro_f1":compute_metrics(test.label.to_numpy()[mask],pred[mask])["macro_f1"] if mask.any() else None,
                     "selected_c":selected_c})
    rows.append({"set":"正规切分 V2 测试集","rows":len(read_csv(DATA/"processed/test.csv")),"seen_fraction":0.0,
                 "macro_f1":float(regular.loc["v2","test_macro_f1"]),"selected_c":float(regular.loc["v2","c"])})
    table("07_leakage_demo",rows)
    save_json(LOGS/"07_leakage_seen_summary.json",{
        "seen_rows":len(details),"opposite_label":sum(row["opposite_label_train_rows"]>0 for row in details),
        "same_label":sum(row["same_label_train_rows"]>0 for row in details),
        "both_label_types":sum(row["opposite_label_train_rows"]>0 and row["same_label_train_rows"]>0 for row in details),
        "old_seen_macro_f1":compute_metrics(test.label.to_numpy()[seen],old_pred[seen])["macro_f1"],
        "old_missed_rows":[row["row_id"] for row in details if row["test_label"]!=row["original_c4_prediction"]]})
    log_step("7（第 2 轮泄漏演示）",start,
             f"- 按原参数重建同一演示切分，重复键 {len(details)} 条。旧 C=4 与扩展网格使用相同行，扩展后选 C={selected_c}。未改主实验切分。")


if __name__=="__main__":
    main()

