"""
HISEMOTIONS 2026 — Evaluate best model on TEST set (honest evaluation).
The dev set scores from combined training are inflated (data leakage).
This script evaluates on the held-out test set.
Run: python3 tasks/hisemotions/src/evaluate_test.py --model_path experiments/best_model
"""
import argparse
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report
import json
from datetime import datetime

LABELS = ["anger", "fear", "joy", "sadness", "surprise", "hope"]
DATA_DIR = "tasks/hisemotions/data"
NUM_LABELS = len(LABELS)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


class EmotionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx], max_length=self.max_len, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float),
        }


def evaluate(model, dataloader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.sigmoid(outputs.logits).cpu().numpy()
            all_preds.append(probs)
            all_labels.append(batch["labels"].numpy())
    return np.vstack(all_preds), np.vstack(all_labels)


def find_best_thresholds(preds, labels):
    thresholds = []
    for i in range(NUM_LABELS):
        best_t, best_f1 = 0.5, 0.0
        for t in np.arange(0.1, 0.9, 0.05):
            f1 = f1_score(labels[:, i], (preds[:, i] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
        thresholds.append(round(best_t, 2))
    return thresholds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="tasks/hisemotions/experiments/best_model")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Loading model from {args.model_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path, num_labels=NUM_LABELS, problem_type="multi_label_classification"
    ).to(DEVICE)

    # Load dev set (for threshold tuning)
    dev_df = pd.read_csv(f"{DATA_DIR}/dev/dev.csv", encoding="utf-8-sig").dropna(subset=["text"])
    for l in LABELS:
        dev_df[l] = dev_df[l].fillna(0).astype(int)

    # Load test set
    test_df = pd.read_csv(f"{DATA_DIR}/test/test.csv", encoding="utf-8-sig").dropna(subset=["text"])
    for l in LABELS:
        test_df[l] = test_df[l].fillna(0).astype(int)

    dev_dataset = EmotionDataset(dev_df["text"].tolist(), dev_df[LABELS].values, tokenizer)
    test_dataset = EmotionDataset(test_df["text"].tolist(), test_df[LABELS].values, tokenizer)
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    # Find thresholds on dev
    print("\n=== Dev Set (threshold tuning) ===")
    dev_preds, dev_labels = evaluate(model, dev_loader)
    thresholds = find_best_thresholds(dev_preds, dev_labels)
    dev_binary = np.array([(dev_preds[:, i] >= thresholds[i]).astype(int) for i in range(NUM_LABELS)]).T
    dev_f1 = f1_score(dev_labels, dev_binary, average="macro", zero_division=0)
    print(f"Dev Macro-F1 (tuned): {dev_f1:.4f}")
    print(f"Thresholds: {thresholds}")

    # Evaluate on test
    print("\n=== Test Set (HONEST evaluation) ===")
    test_preds, test_labels = evaluate(model, test_loader)
    test_binary = np.array([(test_preds[:, i] >= thresholds[i]).astype(int) for i in range(NUM_LABELS)]).T
    test_f1 = f1_score(test_labels, test_binary, average="macro", zero_division=0)

    print(f"Test Macro-F1: {test_f1:.4f}")
    print(classification_report(test_labels, test_binary, target_names=LABELS, zero_division=0))

    per_label = {}
    for i, l in enumerate(LABELS):
        f1 = f1_score(test_labels[:, i], test_binary[:, i], zero_division=0)
        per_label[l] = round(f1, 4)

    # Also try default 0.5 threshold on test
    test_default = (test_preds >= 0.5).astype(int)
    test_f1_default = f1_score(test_labels, test_default, average="macro", zero_division=0)
    print(f"\nTest Macro-F1 (0.5 threshold): {test_f1_default:.4f}")

    # Generate submission CSV
    submission = test_df[["text"]].copy()
    for i, l in enumerate(LABELS):
        submission[l] = test_binary[:, i]
    submission.to_csv("tasks/hisemotions/results/submission.csv", index=False, encoding="utf-8-sig")
    print("\nSubmission saved to tasks/hisemotions/results/submission.csv")

    # Log
    result = {
        "run_id": f"test-eval-{args.model_path.split('/')[-1]}",
        "date": datetime.now().isoformat(timespec="seconds"),
        "task": "hisemotions",
        "hypothesis": "Evaluation on held-out test set will give honest score (dev was used in training for combined mode)",
        "model": args.model_path,
        "metric": "macro-f1",
        "score": round(test_f1, 4),
        "score_dev": round(dev_f1, 4),
        "per_label": per_label,
        "best_thresholds": thresholds,
        "tier": "T3",
        "compute": {"instance": "remote-a6000", "gpu": "RTX A6000", "hours": 0, "cost_usd": 0},
        "config": {"model_path": args.model_path, "eval_split": "test"},
        "reproduce_cmd": f"python3 tasks/hisemotions/src/evaluate_test.py --model_path {args.model_path}",
        "outcome": f"Test macro-F1: {test_f1:.4f} (dev: {dev_f1:.4f})",
        "next_hypothesis": "",
        "interrupt": False,
    }
    with open("tasks/hisemotions/experiments/results.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")

    print(f"\nResult logged.")


if __name__ == "__main__":
    main()
