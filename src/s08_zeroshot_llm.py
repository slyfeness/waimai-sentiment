import argparse
from copy import deepcopy
from pathlib import Path
import re
import time

import torch
from transformers import AutoTokenizer
try:
    from transformers import AutoModelForMultimodalLM as Model
except ImportError:
    from transformers import AutoModelForImageTextToText as Model

from common import CONFIG, LOGS, PREDS, SEED, assert_test_untouched, bootstrap_ci, compute_metrics, get_split, log_step, save_json, set_seed

PROMPT='请判断下面这条外卖评论的情感倾向。只回答"正面"或"负面"，不要输出其他内容。\n评论：{}'


def parse(raw):
    value=re.sub(r"<think>.*?</think>","",raw,flags=re.S)
    if "</think>" in value:
        value=value.rsplit("</think>",1)[-1]
    if "<think>" in value:
        value=value.split("<think>",1)[0]
    pos,neg="正面" in value,"负面" in value
    return int(pos) if pos!=neg else -1


def main():
    assert_test_untouched()
    parser=argparse.ArgumentParser()
    parser.add_argument("--allow-high-pilot-invalid",action="store_true")
    args=parser.parse_args()
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Zero-shot inference must see one GPU")
    start=time.monotonic()
    conf=CONFIG["llm_zeroshot"]
    if conf["mode"]!="local" or conf["enable_thinking"] or conf["temperature"]!=0:
        raise RuntimeError("Expected local greedy non-thinking configuration")
    set_seed(SEED)
    path=Path("/file_storage01/home/weiyu/lanyi/models/Qwen3.5-9B")
    tokenizer=AutoTokenizer.from_pretrained(path,padding_side="left",local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    model=Model.from_pretrained(path,torch_dtype=torch.bfloat16,device_map={"":0},local_files_only=True)
    model.eval()
    generation=deepcopy(model.generation_config)
    generation.do_sample=False
    generation.temperature=None
    generation.top_p=None
    generation.top_k=None
    generation.pad_token_id=tokenizer.pad_token_id
    generation.max_new_tokens=conf["max_new_tokens"]
    test=get_split("test")
    cap=CONFIG["acceptance"]["zero_shot_pilot_rows"]
    cutoff=CONFIG["acceptance"]["zero_shot_invalid_fraction"]
    def prompt(text):
        return tokenizer.apply_chat_template([{"role":"user","content":PROMPT.format(text)}],
                                             tokenize=False,add_generation_prompt=True,enable_thinking=False)
    rendered=prompt(test.text.iloc[0])
    if rendered.rfind("<think>")>rendered.rfind("</think>"):
        raise RuntimeError("Template left an open Thinking block")
    @torch.inference_mode()
    def predict(rows):
        outputs=[]
        buffer=rows.text.to_list()
        size=conf["batch_size"]
        for offset in range(0,len(buffer),size):
            ls=[prompt(t) for t in buffer[offset:offset+size]]
            batch=tokenizer(ls,padding=True,add_special_tokens=False,return_tensors="pt",return_token_type_ids=False)
            batch={k:v.to("cuda:0") for k,v in batch.items()}
            out=model.generate(**batch,generation_config=generation)
            tail=out[:,batch["input_ids"].shape[1]:]
            outputs.extend(tokenizer.batch_decode(tail,skip_special_tokens=True))
            print(f"decoded {min(offset+size,len(rows))}/{len(rows)}",flush=True)
        return outputs
    inference_start=time.monotonic()
    outputs=predict(test.iloc[:cap])
    pilot=[parse(x) for x in outputs]
    invalid=pilot.count(-1)
    save_json(LOGS/"zeroshot_pilot.json",{"rows":len(pilot),"invalid":invalid,"fraction":invalid/len(pilot),
              "enable_thinking":False,"template_has_closed_think":rendered.rfind("</think>")>=0})
    if invalid/len(pilot)>cutoff and not args.allow_high_pilot_invalid:
        test.iloc[:cap][["row_id","text","label"]].assign(pred=pilot,raw_output=outputs).to_csv(PREDS/"llm_zeroshot_pilot.csv",index=False)
        raise SystemExit(25)
    outputs+=predict(test.iloc[cap:])
    seconds=time.monotonic()-inference_start
    pred=[parse(x) for x in outputs]
    test[["row_id","text","label"]].assign(pred=pred,raw_output=outputs).to_csv(PREDS/"llm_zeroshot.csv",index=False)
    invalid=pred.count(-1)
    receipt={"model":conf["local_model"],"class":model.__class__.__name__,"model_path":str(path),
             "enable_thinking":False,"decoding":"greedy","max_new_tokens":conf["max_new_tokens"],
             "batch_size":conf["batch_size"],"pilot_rows":len(pilot),"pilot_invalid":pilot.count(-1),
             "metrics":compute_metrics(test.label,pred),"invalid":invalid,"invalid_fraction":invalid/len(test),
             "macro_f1_ci":bootstrap_ci(test.label,pred),"inference_seconds":seconds,"test_md5_verified":True}
    assert_test_untouched()
    save_json(LOGS/"zeroshot.json",receipt)
    log_step(8,start,f"- 官方模型卡 https://huggingface.co/Qwen/Qwen3.5-9B 。使用本地已存后训练权重，关闭 Thinking，不调用 API。前 {len(pilot)} 条仅检查输出格式，无效 {pilot.count(-1)} 条；全量无效 {invalid} 条。")


if __name__=="__main__":
    main()
