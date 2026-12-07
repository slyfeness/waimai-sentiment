import time

from sklearn.model_selection import train_test_split

from common import CONFIG, DATA, SEED, TRAIN_FILES, dedup_key, log_step, read_csv, save_json, table, test_md5


def summary(name, frame):
    counts = frame.label.value_counts()
    pos = int(counts.get(1,0))
    return {"version":name,"rows":len(frame),"negative":int(counts.get(0,0)),"positive":pos,
            "positive_fraction":pos/len(frame)}


def main():
    start = time.monotonic()
    x = read_csv(DATA/"interim/quality_flags.csv").sort_values("row_id")
    good = x.loc[~x.is_junk & ~x.group_is_conflict].drop_duplicates("group_id")
    ratios = CONFIG["split"]
    trval, test = train_test_split(good,test_size=ratios["test"],stratify=good.label,random_state=SEED)
    tr, val = train_test_split(trval,test_size=ratios["val"]/(ratios["train"]+ratios["val"]),
                               stratify=trval.label,random_state=SEED)
    holdout = set(val.group_id)|set(test.group_id)
    v0 = x.loc[~x.group_id.isin(holdout)]
    v1 = v0.drop_duplicates(["key","label"])
    sets = {"v0":v0,"v1":v1,"v2":tr,"val":val,"test":test}
    keys = {name:set(frame.text.map(dedup_key)) for name,frame in sets.items()}
    comparisons = {f"{a}:{b}":len(keys[a]&keys[b]) for a,b in [("val","test"),*[(v,k) for v in ("v0","v1","v2") for k in ("val","test")]]}
    assert all(count==0 for count in comparisons.values()),comparisons
    anchor_fraction=good.label.eq(1).mean()
    for frame in (tr,val,test):
        assert abs(frame.label.eq(1).mean()-anchor_fraction) < CONFIG["acceptance"]["split_fraction_tolerance"]
    for name,frame in sets.items():
        filename=TRAIN_FILES.get(name,name+".csv")
        frame.sort_values("row_id")[["row_id","text","label","key","group_id"]].to_csv(DATA/"processed"/filename,index=False)
    rows=[summary(n,f) for n,f in sets.items()]
    cleaning={"raw_rows":len(x),"junk_removed":int(x.is_junk.sum()),
              "conflict_removed_after_junk":int((~x.is_junk & x.group_is_conflict).sum()),
              "duplicate_removed_after_conflict":int((~x.is_junk & ~x.group_is_conflict).sum())-len(good),
              "clean_unique_rows":len(good)}
    assert sum(cleaning[k] for k in ("junk_removed","conflict_removed_after_junk","duplicate_removed_after_conflict","clean_unique_rows"))==len(x)
    save_json(DATA/"processed/split_manifest.json",{"seed":SEED,"ratios":ratios,"test_md5":test_md5(),
            "key_overlap":comparisons,"sets":{r["version"]:r for r in rows},"cleaning":cleaning})
    table("03_split_summary",rows)
    log_step(3,start,f"- 严格按规范化键去重并分层切分，重叠数均为零。清洗后 {len(good)} 条，训练 V2 {len(tr)}，验证 {len(val)}，测试 {len(test)}。")


if __name__ == "__main__":
    main()
