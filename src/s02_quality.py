import time

import pandas as pd

from common import CONFIG, DATA, dedup_key, log_step, read_csv, table


def main():
    start = time.monotonic()
    x = read_csv(DATA/"raw/waimai_raw.csv")
    x["key"] = x.text.map(dedup_key)
    exact = x.groupby("text", sort=False)
    keys = x.groupby("key", sort=False)
    x["is_exact_dup"] = exact.row_id.transform("size") > 1
    x["group_id"] = keys.ngroup()
    x["group_size"] = keys.row_id.transform("size")
    x["is_key_dup"] = x.group_size > 1
    x["group_is_conflict"] = keys.label.transform("nunique") > 1
    length = x.key.str.len()
    x["is_junk"] = length < CONFIG["cleaning"]["min_key_len"]
    x["is_short"] = length.between(CONFIG["cleaning"]["min_key_len"], CONFIG["cleaning"]["review_short_max_len"])
    x.to_csv(DATA/"interim/quality_flags.csv", index=False)
    exact_sizes = exact.size()
    key_sizes = keys.size()
    top = x.groupby(["text","label"], sort=False).size().unstack(fill_value=0).reindex(columns=[0,1],fill_value=0)
    top.columns = ["negative","positive"]
    top["count"] = top.sum(axis=1)
    table("02_exact_top10", top.loc[top["count"].gt(1)].sort_values("count",ascending=False,kind="stable").head(10).reset_index())
    conflicts = x.loc[x.group_is_conflict].copy()
    if len(conflicts):
        assert conflicts.groupby("group_id").label.nunique().eq(2).all()
        printed = conflicts.groupby(["group_id","label"]).size().unstack(fill_value=0).rename(columns={0:"negative_count", 1:"positive_count"})
        conflicts = conflicts.join(printed, on="group_id")
    table("02_conflicts", conflicts[["row_id","text","label","key","group_id","negative_count","positive_count"]] if len(conflicts) else conflicts[["row_id","text","label","key","group_id"]])
    table("02_junk",x.loc[x.is_junk,["row_id","text","label","key"]])
    table("02_short",x.loc[x.is_short,["row_id","text","label","key"]])
    table("02_short_label_counts",x.loc[x.is_short].groupby("label").size().rename("rows").reset_index())
    rows = []
    for name, mask, groups, extra in [
        ("exact_duplicate",x.is_exact_dup,int((exact_sizes>1).sum()),int((exact_sizes-1).sum())),
        ("normalized_duplicate",x.is_key_dup,int((key_sizes>1).sum()),int((key_sizes-1).sum())),
        ("label_conflict",x.group_is_conflict,x.loc[x.group_is_conflict,"group_id"].nunique(),None),
        ("junk",x.is_junk,x.loc[x.is_junk,"group_id"].nunique(),None),
        ("short",x.is_short,x.loc[x.is_short,"group_id"].nunique(),None),
    ]:
        rows.append({"issue":name,"groups":groups,"rows":int(mask.sum()),"fraction":float(mask.mean()),"extra_rows":extra})
    assert rows[1]["rows"] >= rows[0]["rows"] and rows[1]["extra_rows"] >= rows[0]["extra_rows"]
    table("02_quality_summary",rows)
    log_step(2,start,f"- 质量标记覆盖 {len(x)} 条。冲突组 {rows[2]['groups']}，无意义 {rows[3]['rows']}；这一步只标记。")


if __name__ == "__main__":
    main()
