import json
import re

import numpy as np

from common import CONFIG, DATA, LOGS, PREDS, ROOT, TABLES, VERSIONS, assert_test_untouched, compute_metrics, get_split, load_json, read_csv, save_json

assert_test_untouched()
manifest=load_json(DATA/"processed/split_manifest.json")
assert all(i==0 for i in manifest["key_overlap"].values())
assert len(manifest["key_overlap"])==9
test=get_split("test")
checked=[]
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
summary={"status":"COMPLETE","verified_prediction_sets":len(checked),"predictions":checked,
         "test_md5":manifest["test_md5"],
         "data":load_json(LOGS/"01_data_gate.json"),"cleaning":manifest["cleaning"],
         "label_conflict_groups":int(quality.loc["label_conflict","groups"]),
         "cleanlab":cleanlab,"bert_runs":read_csv(TABLES/"06_bert_runs.csv").to_dict("records"),
         "comparisons":read_csv(TABLES/"07_exp1_data_versions.csv").to_dict("records"),
         "v3_pair":read_csv(TABLES/"07_exp2_models.csv").iloc[0].to_dict(),
         "zero_shot":load_json(LOGS/"zeroshot.json"),"leakage":read_csv(TABLES/"07_leakage_demo.csv").to_dict("records"),
         "error_reviewed":len(err)}
save_json(LOGS/"FINAL_SUMMARY.json",summary)
print(json.dumps({"verified_prediction_sets":len(checked),"report":str(report),
                  "md5":manifest["test_md5"],"BERT_runs":len(summary["bert_runs"])},ensure_ascii=False))
