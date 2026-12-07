from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import time
import unicodedata

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(os.environ.get("WAIMAI_ROOT", Path(__file__).absolute().parents[1]))
DATA = ROOT / "data"
RESULT = ROOT / "results"
TABLES = RESULT / "tables"
FIGURES = RESULT / "figures"
PREDS = RESULT / "preds"
LOGS = RESULT / "logs"
CONFIG_PATH = ROOT / "configs/config.yaml"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
SEED = CONFIG["seed"]
VERSIONS = ("v0", "v1", "v2", "v3")
TRAIN_FILES = dict(zip(VERSIONS, ("train_v0_raw.csv", "train_v1_dedup.csv", "train_v2_clean.csv", "train_v3_cleanlab.csv")))


def set_seed(seed=SEED):
    import torch
    from transformers import set_seed as transformer_seed

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    transformer_seed(seed)


def normalize_text(value):
    return " ".join(unicodedata.normalize("NFKC", value).strip().split()).lower()


def dedup_key(value):
    return "".join(c for c in normalize_text(value)
                   if not c.isspace() and unicodedata.category(c)[0] not in "PSZ")


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False)


def get_split(name):
    filename = TRAIN_FILES[name] if name in TRAIN_FILES else f"{name}.csv"
    return read_csv(DATA / "processed" / filename)


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_md5():
    return hashlib.md5((DATA / "processed/test.csv").read_bytes(), usedforsecurity=False).hexdigest()


def assert_test_untouched():
    manifest = load_json(DATA / "processed/split_manifest.json")
    if test_md5() != manifest["test_md5"]:
        raise RuntimeError("test.csv MD5 changed")


def compute_metrics(y_true, y_pred):
    """Invalid outputs (-1) are errors and retain a separate confusion column."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    labels = [0, 1, -1] if np.any(y_pred == -1) else [0, 1]
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_f1": float(f1.mean()),
            "classes": {str(i): {"precision": float(precision[i]), "recall": float(recall[i]),
                                 "f1": float(f1[i]), "support": int(support[i])} for i in (0, 1)},
            "confusion": confusion_matrix(y_true, y_pred, labels=labels)[:2].tolist(),
            "prediction_labels": labels}


def sampled_macro(y, pred, indexes):
    y, pred = y[indexes], pred[indexes]
    scores = []
    for label in (0, 1):
        truth, guessed = y == label, pred == label
        numerator = 2 * (truth & guessed).sum(axis=1)
        denominator = truth.sum(axis=1) + guessed.sum(axis=1)
        scores.append(np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                                where=denominator != 0))
    return (scores[0] + scores[1]) / 2


def bootstrap_ci(y_true, y_pred, n=None, seed=SEED):
    y, pred = np.asarray(y_true), np.asarray(y_pred)
    n = CONFIG["bootstrap"]["n"] if n is None else n
    indexes = np.random.default_rng(seed).integers(0, len(y), size=(n, len(y)))
    return np.quantile(sampled_macro(y, pred, indexes), [0.025, 0.975]).tolist()


def paired_bootstrap_diff(y_true, pred_a, pred_b):
    y, a, b = map(np.asarray, (y_true, pred_a, pred_b))
    indexes = np.random.default_rng(SEED).integers(0, len(y), size=(CONFIG["bootstrap"]["n"], len(y)))
    return np.quantile(sampled_macro(y, a, indexes) - sampled_macro(y, b, indexes), [0.025, 0.975]).tolist()


def setup_chinese_font():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager

    path = load_json(LOGS / "env_hardware.json")["cjk_font"]
    font_manager.fontManager.addfont(path)
    font = font_manager.FontProperties(fname=path)
    matplotlib.rcParams.update({"font.family": font.get_name(), "axes.unicode_minus": False, "figure.dpi": 150})
    return path


def table(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(TABLES / f"{name}.csv", index=False)
    cols = [str(c) for c in frame.columns]
    def cell(x):
        if isinstance(x, (float, np.floating)):
            return f"{x:.6g}"
        return str(x).replace("|", "\\|").replace("\n", "<br>")
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    lines += ["| " + " | ".join(cell(x) for x in row) + " |" for row in frame.itertuples(index=False, name=None)]
    (TABLES / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def log_step(step, start, detail):
    entry = f"\n## 第 {step} 步\n\n- 作业 `{os.environ.get('SLURM_JOB_ID','unknown')}`，脚本用时 {time.monotonic()-start:.2f} 秒。\n{detail}\n"
    with (ROOT / "RUN_LOG.md").open("a", encoding="utf-8") as stream:
        stream.write(entry)
