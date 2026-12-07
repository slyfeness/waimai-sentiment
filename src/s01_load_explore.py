from __future__ import annotations

import math
import time

from datasets import load_dataset

from common import CONFIG, CONFIG_PATH, DATA, FIGURES, LOGS, ROOT, log_step, save_json, setup_chinese_font, table
import pandas as pd
from transformers import AutoTokenizer
import yaml


def main():
    start = time.monotonic()
    source = load_dataset("XiangPan/waimai_10k")
    frames = []
    for name, split in source.items():
        print(name, split.features, flush=True)
        frame = split.to_pandas()
        text_col = next((k for k in ("review", "text") if k in frame), None)
        if text_col is None or "label" not in frame:
            raise ValueError(f"Unexpected fields: {frame.columns.tolist()}")
        frame = frame[[text_col, "label"]].rename(columns={text_col: "text"})
        frame["orig_split"] = name
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data.insert(0, "row_id", range(len(data)))
    n = len(data)
    missing_text = int(data.text.isna().sum())
    missing_label = int(data.label.isna().sum())
    labels = set(data.label.dropna().unique())
    positive = int((data.label == 1).sum())
    negative = int((data.label == 0).sum())
    overview = {"total": n, "positive": positive, "negative": negative,
                "positive_fraction": positive / n, "positive_to_negative": positive / negative if negative else None,
                "missing_text": missing_text, "missing_label": missing_label,
                "empty_string": int(data.text.eq("").sum())}
    data.to_csv(DATA / "raw/waimai_raw.csv", index=False)
    table("01_overview", [overview])
    limits = CONFIG["acceptance"]
    ok = (limits["rows"][0] <= n <= limits["rows"][1] and
          limits["positive_fraction"][0] <= positive/n <= limits["positive_fraction"][1] and
          labels == {0, 1} and not missing_label)
    save_json(LOGS/"01_data_gate.json", {"passed": ok, **overview})
    if not ok:
        log_step(1, start, f"- 数据验收未通过。实测 {overview}，标签集合 {labels}。")
        raise SystemExit(21)
    text = data.text.fillna("").astype(str)
    lengths = text.str.len()
    summaries = []
    for lbl, group in lengths.groupby(data.label):
        q = group.quantile([.25,.5,.75,.95,.99])
        summaries.append({"label": int(lbl), "min": int(group.min()), "q25": q[.25], "median": q[.5],
                          "mean": group.mean(), "q75": q[.75], "q95": q[.95], "q99": q[.99], "max": int(group.max())})
    table("01_length_stats", summaries)
    setup_chinese_font()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    bars = ax.bar(["负向", "正向"], [negative, positive], color=["#d47c6c", "#398371"])
    ax.bar_label(bars)
    ax.set(ylabel="样本数", title="外卖评论标签分布")
    fig.tight_layout()
    fig.savefig(FIGURES/"01_label_dist.png")
    plt.close(fig)
    fig, ax = plt.subplots()
    upper = math.ceil(lengths.quantile(.99))
    for lbl, name in [(0,"负向"),(1,"正向")]:
        ax.hist(lengths[data.label.eq(lbl)], bins=40, range=(0,upper+1), label=name, alpha=.55)
    ax.set(xlabel="字符长度（截到第 99 百分位）", ylabel="样本数", title="两类评论的长度分布")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES/"01_length_hist.png")
    plt.close(fig)

    tokenizer = AutoTokenizer.from_pretrained(ROOT/"models/bert_source", local_files_only=True)
    counts = []
    values = text.to_list()
    for offset in range(0, len(values), 512):
        counts.extend(map(len, tokenizer(values[offset:offset+512], truncation=False, verbose=False)["input_ids"]))
    series = pd.Series(counts)
    initial = CONFIG["bert"]["max_length"]
    coverage = float(series.le(initial).mean())
    q99 = float(series.quantile(.99))
    multiple, cap = limits["length_multiple"], limits["length_cap"]
    selected = initial if coverage >= limits["token_coverage"] else min(cap, math.ceil(q99/multiple) * multiple)
    if selected != initial:
        source_yaml = CONFIG_PATH.read_text()
        CONFIG["bert"]["max_length"] = selected
        CONFIG_PATH.write_text(yaml.safe_dump(CONFIG, sort_keys=False, allow_unicode=True), encoding="utf-8")
    table("01_token_coverage", [{"initial_max_length": initial, "initial_coverage": coverage, "token_q99": q99,
                                  "selected_max_length": selected, "final_coverage": float(series.le(selected).mean())}])
    log_step(1, start, f"- 原始字段按实际映射；正向=1，负向=0。总数 {n}，正 {positive}，负 {negative}。"
             f"分词长度上限 {initial} → {selected}，原上限完整覆盖率 {coverage:.6f}。")


if __name__ == "__main__":
    main()
