import time

import pandas as pd

from common import ROOT, TABLES, assert_test_untouched, log_step, table

assert_test_untouched()
start=time.monotonic()
ranked=pd.read_csv(TABLES/"05b_cleanlab_issues.csv").head(50)
review=pd.read_csv(ROOT/"src/cleanlab_review.tsv",sep="\t",header=None,names=["rank","row_id","review","reason"])
result=ranked.merge(review,on=["rank","row_id"],validate="one_to_one")
assert len(result)==len(review)==len(ranked)==50
table("05b_cleanlab_top50_review",result)
labels=["确实标错","有歧义","标签没错"]
rows=[{"review":name,"count":int(result.review.eq(name).sum()),"fraction":float(result.review.eq(name).mean())} for name in labels]
table("05b_cleanlab_review_summary",rows)
log_step("5b 抽查",start,f"- Codex 逐条审阅前 {len(result)} 条，分布为 {[(r['review'],r['count']) for r in rows]}。原始判断按排名和 row_id 留档。")
