import argparse
from copy import deepcopy
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup

from common import CONFIG, LOGS, PREDS, ROOT, assert_test_untouched, bootstrap_ci, compute_metrics, get_split, normalize_text, save_json, set_seed


class Examples(Dataset):
    def __init__(self, frame, tokenizer, max_length):
        self.text=frame.text.map(normalize_text).tolist()
        self.labels=frame.label.astype(int).tolist()
        self.batch=tokenizer(self.text,max_length=max_length,truncation=True)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self,index):
        return {**{k:v[index] for k,v in self.batch.items()},"labels":self.labels[index]}


def main():
    assert_test_untouched()
    parser=argparse.ArgumentParser()
    parser.add_argument("--train_version",required=True,choices=["v0","v1","v2","v3"])
    parser.add_argument("--seed",required=True,type=int)
    args=parser.parse_args()
    version,seed=args.train_version,args.seed
    if seed not in CONFIG["bert_seeds"]:
        raise ValueError(f"Unconfigured BERT seed: {seed}")
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Each BERT process must see exactly one GPU")
    conf=CONFIG["bert"]
    set_seed(seed)
    torch.set_float32_matmul_precision("high" if conf["tf32"] else "highest")
    torch.backends.cudnn.allow_tf32=conf["tf32"]
    device=torch.device("cuda:0")
    source=ROOT/"models/bert_source"
    tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True)
    train,val=get_split(version),get_split("val")
    generator=torch.Generator().manual_seed(seed)
    padding=DataCollatorWithPadding(tokenizer,padding=True if conf["dynamic_padding"] else "max_length",
                                    max_length=None if conf["dynamic_padding"] else conf["max_length"])
    def loader(frame,shuffle=False):
        return DataLoader(Examples(frame,tokenizer,conf["max_length"]),batch_size=conf["batch_size"],
                          shuffle=shuffle,collate_fn=padding,num_workers=conf["dataloader_num_workers"],
                          pin_memory=True,generator=generator if shuffle else None)
    train_loader=loader(train,True)
    val_loader=loader(val)
    model=AutoModelForSequenceClassification.from_pretrained(source,num_labels=2,local_files_only=True).to(device)
    no_decay=lambda name: name.endswith(".bias") or "LayerNorm.weight" in name
    named=list(model.named_parameters())
    optimizer=torch.optim.AdamW([
        {"params":[p for name,p in named if not no_decay(name)],"weight_decay":conf["weight_decay"]},
        {"params":[p for name,p in named if no_decay(name)],"weight_decay":0.0},
    ],lr=conf["lr"])
    steps=len(train_loader)*conf["epochs"]
    scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=math.ceil(steps*conf["warmup_ratio"]),
                                              num_training_steps=steps)

    def autocast():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=conf["bf16"])

    @torch.inference_mode()
    def infer(batches):
        model.eval()
        out=[]
        for cpu in batches:
            batch={k:v.to(device,non_blocking=True) for k,v in cpu.items() if k!="labels"}
            with autocast():
                logits=model(**batch).logits
            out.append(logits.float().softmax(dim=-1).cpu().numpy())
        return np.concatenate(out)

    start=time.monotonic()
    best_score=-1
    history=[]
    best_state=None
    best_epoch=None
    for epoch in range(1,conf["epochs"]+1):
        model.train()
        running=torch.zeros((),device=device)
        count=0
        for cpu in train_loader:
            batch={k:v.to(device,non_blocking=True) for k,v in cpu.items()}
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                loss=model(**batch).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            n=batch["labels"].numel()
            count+=n
            running+=loss.detach()*n
        mean_loss=float(running.item()/count)
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"Non-finite epoch {epoch} training loss")
        pred=infer(val_loader).argmax(axis=1)
        score=compute_metrics(val.label,pred)["macro_f1"]
        row={"epoch":epoch,"train_loss":mean_loss,"val_macro_f1":score}
        history.append(row)
        print(row,flush=True)
        if score>best_score:
            best_score,best_epoch=score,epoch
            best_state={key:val.detach().cpu().clone() for key,val in model.state_dict().items()}
    torch.cuda.synchronize()
    train_seconds=time.monotonic()-start
    receipt={"version":version,"seed":seed,"device":torch.cuda.get_device_name(0),
             "train_rows":len(train),"history":history,"best_epoch":best_epoch,
             "val_macro_f1":best_score,"train_seconds":train_seconds}
    name=f"bert_{version}_s{seed}"
    if best_score<CONFIG["acceptance"]["minimum_bert_f1"]:
        save_json(LOGS/f"{name}_low_validation.json",receipt)
        raise RuntimeError(f"Best validation Macro-F1 {best_score:.4f} too low")
    model.load_state_dict(best_state)
    model.save_pretrained(ROOT/"models"/name,state_dict=best_state)
    assert_test_untouched()
    test=get_split("test")
    test_loader=loader(test)
    start=time.monotonic()
    probabilities=infer(test_loader)
    torch.cuda.synchronize()
    inference_seconds=time.monotonic()-start
    pred=probabilities.argmax(axis=1)
    metrics=compute_metrics(test.label,pred)
    confidence=bootstrap_ci(test.label,pred)
    output=PREDS/f"{name}.csv"
    test[["row_id","text","label"]].assign(pred=pred,prob_pos=probabilities[:,1]).to_csv(output.with_suffix(".part"),index=False)
    output.with_suffix(".part").replace(output)
    receipt.update(metrics=metrics,macro_f1_ci=confidence,inference_seconds=inference_seconds,test_md5_verified=True)
    save_json(LOGS/f"{name}.json",receipt)
    print(f"COMPLETE {name} val={best_score:.5f} test={metrics['macro_f1']:.5f} training_seconds={train_seconds:.2f}")


if __name__=="__main__":
    main()
