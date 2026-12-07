import json
import re

import numpy as np

from common import CONFIG, DATA, FIGURES, LOGS, PREDS, ROOT, TABLES, VERSIONS, assert_test_untouched, compute_metrics, get_split, load_json, read_csv, save_json

assert_test_untouched()
manifest=load_json(DATA/"processed/split_manifest.json")
assert all(i==0 for i in manifest["key_overlap"].values())
assert len(manifest["key_overlap"])==9
test=get_split("test")
checked=[]
bert_v3_metrics=[]
for name in [*[f"tfidf_{v}" for v in VERSIONS], "tfidf_v2_word",
             *[f"bert_{v}_s{s}" for v in VERSIONS for s in CONFIG["bert_seeds"]],"llm_zeroshot"]:
    pred=read_csv(PREDS/f"{name}.csv")
    assert test[["row_id","label"]].equals(pred[["row_id","label"]]),name
    metrics=compute_metrics(test.label,pred.pred)
    receipt=load_json(LOGS/("zeroshot.json" if name=="llm_zeroshot" else f"{name}.json"))
    assert receipt["test_md5_verified"]
    for k in ("accuracy","macro_f1"):
        assert np.isclose(metrics[k],receipt["metrics"][k],rtol=0,atol=1e-12), (name,k)
    checked.append(name)
    if name.startswith("bert_v3_s"):
        bert_v3_metrics.append(metrics)
report=ROOT/"report/report.md"
body=report.read_text(encoding="utf-8")
for link in re.findall(r"\]\(([^)]+)\)",body):
    if link.startswith("../"):
        assert (report.parent/link).is_file(),link
assert len(re.findall(r"^## [1-9][0]?\.",body,re.M))==10
quality=read_csv(TABLES/"02_quality_summary.csv").set_index("issue")
cleanlab=load_json(LOGS/"05b_summary.json")
review=read_csv(TABLES/"05b_cleanlab_top50_review.csv")
assert len(review)==50 and not review.reason.eq("").any()
err=read_csv(TABLES/"09_errors_labeled.csv")
errors=read_csv(TABLES/"09_errors_bert.csv")
assert len(err)==min(150,len(errors)) and not err.reason.eq("").any()
required=("07_exp1_data_versions","07_exp2_models","07_exp2_round1_check","07_bert_version_bootstrap",
          "07_leakage_seen_detail","11_error_overlap","11_all_wrong_review","11_all_wrong_categories","11_ceiling_estimate")
for stem in required:
    for suffix in (".csv",".md"):
        assert (TABLES/(stem+suffix)).stat().st_size>0, stem
from PIL import Image
for filename in ("10_data_to_intelligence.png","11_error_overlap.png"):
    with Image.open(FIGURES/filename) as image:
        image.verify()

runs=read_csv(TABLES/"06_bert_runs.csv")
v3=runs.loc[runs.version.eq("v3")]
assert sorted(v3.seed.tolist())==sorted(CONFIG["bert_seeds"])
main=read_csv(TABLES/"07_main_results.csv")
assert main.model.iloc[0]=="BERT V3（3 种子均值 ± 标准差）"
keyed_values={"test_accuracy":v3.test_accuracy,"test_macro_f1":v3.test_macro_f1,
              "positive_f1":[m["classes"]["1"]["f1"] for m in bert_v3_metrics],
              "negative_f1":[m["classes"]["0"]["f1"] for m in bert_v3_metrics]}
for name,values in keyed_values.items():
    shown=f"{np.mean(values):.6f} ± {np.std(values,ddof=1):.6f}"
    assert main.loc[0,name]==shown and shown in body,(name,shown)
assert main.model.str.contains("错误分析所用").sum()==1
pair=read_csv(TABLES/"07_exp2_models.csv")
assert list(pair.seed)==[*(str(s) for s in CONFIG["bert_seeds"]),"mean"]
assert len(read_csv(TABLES/"07_bert_version_bootstrap.csv"))==3
assert len(read_csv(TABLES/"07_leakage_seen_detail.csv"))==15
overlap=read_csv(TABLES/"11_error_overlap.csv")
assert overlap.loc[overlap.partition,"rows"].sum()==len(test)
review=read_csv(TABLES/"11_all_wrong_review.csv")
base=[read_csv(PREDS/f"{name}.csv") for name in ("bert_v3_s42","tfidf_v3","llm_zeroshot")]
mask=np.logical_and.reduce([pred.pred.ne(test.label).to_numpy() for pred in base])
assert review.row_id.is_unique and set(review.row_id)==set(test.loc[mask,"row_id"])
assert review.reason.str.strip().ne("").all()
assert "标签质量可能限制了当前评分" in body
assert "最大绝对变化出现在" not in body
summary={"status":"COMPLETE","verified_prediction_sets":len(checked),"predictions":checked,
         "test_md5":manifest["test_md5"],
         "data":load_json(LOGS/"01_data_gate.json"),"cleaning":manifest["cleaning"],
         "label_conflict_groups":int(quality.loc["label_conflict","groups"]),
         "cleanlab":cleanlab,"bert_runs":read_csv(TABLES/"06_bert_runs.csv").to_dict("records"),
         "comparisons":read_csv(TABLES/"07_exp1_data_versions.csv").to_dict("records"),
         "v3_pairs":pair.to_dict("records"),"ceiling":load_json(LOGS/"11_ceiling_summary.json"),
         "zero_shot":load_json(LOGS/"zeroshot.json"),"leakage":read_csv(TABLES/"07_leakage_demo.csv").to_dict("records"),
         "error_reviewed":len(err)}
save_json(LOGS/"FINAL_SUMMARY.json",summary)
print(json.dumps({"verified_prediction_sets":len(checked),"report":str(report),
                  "md5":manifest["test_md5"],"BERT_runs":len(summary["bert_runs"]),
                  "required_revision_tables":len(required),"common_wrong_reviews":len(review),"figures_verified":2},ensure_ascii=False))
