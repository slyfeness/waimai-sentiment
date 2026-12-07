import collections
import math
import re
import time

import jieba
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from wordcloud import WordCloud

from common import FIGURES, ROOT, SEED, get_split, log_step, normalize_text, setup_chinese_font, table


def main():
    start=time.monotonic()
    font=setup_chinese_font()
    import matplotlib.pyplot as plt

    stop=set((ROOT/"src/stopwords_zh.txt").read_text(encoding="utf-8").split())
    stop.difference_update(["外卖","送","点","份","商家","店"])
    data=get_split("v2")
    counts=collections.defaultdict(collections.Counter)
    lengths=collections.defaultdict(list)
    for text,label in zip(data.text,data.label):
        text=normalize_text(text)
        lengths[label].append(len(text))
        counts[label].update(word for word in jieba.lcut(text,cut_all=False)
                             if word not in stop and re.search(r"[\w\u4e00-\u9fff]",word))
    for flag,label in [("pos",1),("neg",0)]:
        table(f"04_top_words_{flag}",[{"word":w,"count":n} for w,n in counts[label].most_common(30)])
        cloud=WordCloud(font_path=font,width=1100,height=760,background_color="white",random_state=SEED)
        fig,ax=plt.subplots(figsize=(8,5))
        ax.imshow(cloud.generate_from_frequencies(counts[label]),interpolation="bilinear")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(FIGURES/f"04_wordcloud_{flag}.png")
        plt.close(fig)
    words=counts[0].keys()|counts[1].keys()
    totals={i:sum(counts[i].values()) for i in (0,1)}
    distinctive=[]
    for word in words:
        a,b=counts[1][word],counts[0][word]
        if a+b>=5:
            score=math.log((a+1)/(totals[1]-a+1))-math.log((b+1)/(totals[0]-b+1))
            distinctive.append({"word":word,"positive_count":a,"negative_count":b,"log_odds":score})
    distinctive.sort(key=lambda row:(row["log_odds"],row["word"]))
    low,high=distinctive[:30],list(reversed(distinctive[-30:]))
    table("04_discriminative_words",[{"direction":d,**row} for d,rows in [("负向",low),("正向",high)] for row in rows])
    fig,axes=plt.subplots(1,2,figsize=(10,9))
    for ax, rows, label, color in zip(axes,(low[:20],high[:20]),("负向区分词","正向区分词"),("#c97769","#369a85")):
        ax.barh([x["word"] for x in reversed(rows)],[abs(x["log_odds"]) for x in reversed(rows)],color=color)
        ax.set_title(label)
        ax.set_xlabel("对数几率比绝对值")
    fig.tight_layout()
    fig.savefig(FIGURES/"04_top_words_bar.png")
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].boxplot([lengths[0],lengths[1]],tick_labels=["负向","正向"],showfliers=False)
    axes[0].set_ylabel("评论字符数")
    bins=pd.qcut(data.text.map(lambda x:len(normalize_text(x))),5,duplicates="drop")
    rates=data.groupby(bins,observed=True).label.mean()
    axes[1].bar([str(x) for x in rates.index],rates.values,color="#398371")
    axes[1].tick_params(axis="x",rotation=35)
    axes[1].set_ylabel("正向比例")
    fig.tight_layout()
    fig.savefig(FIGURES/"04_length_vs_label.png")
    plt.close(fig)
    test=mannwhitneyu(lengths[1],lengths[0],alternative="two-sided")
    table("04_length_test",[{"u":test.statistic,"p":test.pvalue,"positive_median":np.median(lengths[1]),
                              "negative_median":np.median(lengths[0]),"median_difference":np.median(lengths[1])-np.median(lengths[0])}])
    rows=[]
    for label,group in data.groupby("label"):
        for kind,regex in [("negation","不|没|别|无|非"),("contrast","但是|不过|可惜|就是|但")]:
            flags=group.text.str.contains(regex,regex=True)
            rows.append({"label":int(label),"type":kind,"rows":int(flags.sum()),"fraction":float(flags.mean())})
    table("04_negation_contrast",rows)
    log_step(4,start,f"- 仅分析 V2 训练集 {len(data)} 条。高频词、区分词和长度检验均已导出，Mann–Whitney U 的 p={test.pvalue:.6g}。")


if __name__ == "__main__":
    main()
