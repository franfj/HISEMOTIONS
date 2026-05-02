"""
HISEMOTIONS 2026 — Baseline: TF-IDF + Logistic Regression (multi-label)
Run: python tasks/hisemotions/src/baseline_tfidf.py
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, classification_report
import json
from datetime import datetime

LABELS = ["anger", "fear", "joy", "sadness", "surprise", "hope"]
DATA_DIR = "tasks/hisemotions/data"

# Load data
train = pd.read_csv(f"{DATA_DIR}/train/train.csv", encoding="utf-8-sig")
dev = pd.read_csv(f"{DATA_DIR}/dev/dev.csv", encoding="utf-8-sig")

# Clean empty texts
train = train.dropna(subset=["text"])
train = train[train["text"].str.strip() != ""]
# Fill NaN labels with 0
for l in LABELS:
    train[l] = train[l].fillna(0).astype(int)
    dev[l] = dev[l].fillna(0).astype(int)

print(f"Train: {len(train)} samples, Dev: {len(dev)} samples")
print(f"\nLabel distribution (train):")
for l in LABELS:
    print(f"  {l}: {train[l].sum()} ({train[l].mean():.1%})")
print(f"\nLabel distribution (dev):")
for l in LABELS:
    print(f"  {l}: {dev[l].sum()} ({dev[l].mean():.1%})")

# TF-IDF features
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)
X_train = tfidf.fit_transform(train["text"])
X_dev = tfidf.transform(dev["text"])

y_train = train[LABELS].values
y_dev = dev[LABELS].values

# Train OneVsRest Logistic Regression
clf = OneVsRestClassifier(
    LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
)
clf.fit(X_train, y_train)

# Predict
y_pred = clf.predict(X_dev)

# Evaluate
macro_f1 = f1_score(y_dev, y_pred, average="macro")
print(f"\n=== Results on Dev ===")
print(f"Macro F1: {macro_f1:.4f}")
print(f"\nPer-class report:")
print(classification_report(y_dev, y_pred, target_names=LABELS, zero_division=0))

# Per-label F1
per_label = {}
for i, l in enumerate(LABELS):
    f1 = f1_score(y_dev[:, i], y_pred[:, i], zero_division=0)
    per_label[l] = round(f1, 4)
    print(f"  {l}: F1={f1:.4f} (support={y_dev[:, i].sum()})")

# Log result
result = {
    "run_id": "tfidf-lr-baseline",
    "date": datetime.now().isoformat(timespec="seconds"),
    "task": "hisemotions",
    "hypothesis": "TF-IDF + LR baseline will establish a floor above the LLM zero-shot baselines (0.12-0.26) by capturing lexical emotion signals despite historical orthography",
    "model": "tfidf-logreg",
    "metric": "macro-f1",
    "score": round(macro_f1, 4),
    "per_label": per_label,
    "tier": "T3",
    "compute": {"instance": "local-m4", "gpu": "none", "hours": 0.01, "cost_usd": 0.0},
    "config": {"max_features": 10000, "ngram_range": [1, 2], "C": 1.0, "class_weight": "balanced"},
    "reproduce_cmd": "python tasks/hisemotions/src/baseline_tfidf.py",
    "outcome": "",
    "next_hypothesis": "",
    "interrupt": False,
}

print(f"\nMacro F1: {macro_f1:.4f}")
# Write outcome after seeing results
if macro_f1 > 0.26:
    result["outcome"] = f"Hypothesis confirmed. TF-IDF+LR achieves {macro_f1:.4f}, above best LLM baseline (0.26)."
    result["next_hypothesis"] = "XLM-RoBERTa fine-tuned on train will capture contextual features that TF-IDF misses, especially for co-occurring emotions."
else:
    result["outcome"] = f"Hypothesis rejected. TF-IDF+LR only achieves {macro_f1:.4f}, not above LLM baseline."
    result["next_hypothesis"] = "Skip to transformer-based approach; lexical features insufficient for this domain."

with open("tasks/hisemotions/experiments/results.jsonl", "a") as f:
    f.write(json.dumps(result) + "\n")

print(f"\nResult logged to experiments/results.jsonl")
