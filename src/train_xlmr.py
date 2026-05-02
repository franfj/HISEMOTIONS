"""
HISEMOTIONS 2026 — XLM-RoBERTa fine-tuning for multi-label emotion detection.
Supports training on train, dev, or both with sample weighting.
Run: python tasks/hisemotions/src/train_xlmr.py [--mode train|dev|combined]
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

# Use MPS if available (Apple Silicon)
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
print(f"Using device: {DEVICE}")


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
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float),
        }


def load_data(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    for l in LABELS:
        df[l] = df[l].fillna(0).astype(int)
    return df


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
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    return all_preds, all_labels


def find_best_thresholds(preds, labels):
    """Find per-label thresholds that maximize macro-F1 on dev."""
    best_thresholds = []
    for i in range(NUM_LABELS):
        best_t, best_f1 = 0.5, 0.0
        for t in np.arange(0.1, 0.9, 0.05):
            pred_binary = (preds[:, i] >= t).astype(int)
            f1 = f1_score(labels[:, i], pred_binary, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
        best_thresholds.append(round(best_t, 2))
    return best_thresholds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="train", choices=["train", "dev_cv", "combined"])
    parser.add_argument("--model_name", default="xlm-roberta-base")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_len", type=int, default=128)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load data
    train_df = load_data(f"{DATA_DIR}/train/train.csv")
    dev_df = load_data(f"{DATA_DIR}/dev/dev.csv")

    if args.mode == "train":
        train_texts = train_df["text"].tolist()
        train_labels = train_df[LABELS].values
    elif args.mode == "combined":
        # Combine train + dev, upweight dev 5x (gold labels are more reliable)
        combined = pd.concat([train_df] + [dev_df] * 5, ignore_index=True)
        train_texts = combined["text"].tolist()
        train_labels = combined[LABELS].values
    elif args.mode == "dev_cv":
        # Train on dev only (small but gold)
        train_texts = dev_df["text"].tolist()
        train_labels = dev_df[LABELS].values

    dev_texts = dev_df["text"].tolist()
    dev_labels = dev_df[LABELS].values

    print(f"Mode: {args.mode}")
    print(f"Training samples: {len(train_texts)}, Dev samples: {len(dev_texts)}")

    # Tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=NUM_LABELS,
        problem_type="multi_label_classification",
    ).to(DEVICE)

    train_dataset = EmotionDataset(train_texts, train_labels, tokenizer, args.max_len)
    dev_dataset = EmotionDataset(dev_texts, dev_labels, tokenizer, args.max_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    best_macro_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    patience = 2

    for epoch in range(args.epochs):
        # Train
        model.train()
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # Evaluate on dev
        preds, true_labels = evaluate(model, dev_loader)
        thresholds = find_best_thresholds(preds, true_labels)
        pred_binary = np.array([(preds[:, i] >= thresholds[i]).astype(int) for i in range(NUM_LABELS)]).T
        macro_f1 = f1_score(true_labels, pred_binary, average="macro", zero_division=0)

        # Also compute with default 0.5 threshold
        pred_default = (preds >= 0.5).astype(int)
        macro_f1_default = f1_score(true_labels, pred_default, average="macro", zero_division=0)

        print(f"Epoch {epoch+1}/{args.epochs} — Loss: {avg_loss:.4f} — "
              f"Macro-F1 (0.5): {macro_f1_default:.4f} — "
              f"Macro-F1 (tuned): {macro_f1:.4f} — "
              f"Thresholds: {thresholds}")

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_epoch = epoch + 1
            best_thresholds = thresholds
            patience_counter = 0
            # Save best model
            model.save_pretrained("tasks/hisemotions/experiments/best_model")
            tokenizer.save_pretrained("tasks/hisemotions/experiments/best_model")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Final evaluation with best model
    model = AutoModelForSequenceClassification.from_pretrained(
        "tasks/hisemotions/experiments/best_model",
        num_labels=NUM_LABELS,
        problem_type="multi_label_classification",
    ).to(DEVICE)
    preds, true_labels = evaluate(model, dev_loader)
    pred_binary = np.array([(preds[:, i] >= best_thresholds[i]).astype(int) for i in range(NUM_LABELS)]).T

    print(f"\n=== Best Results (epoch {best_epoch}) ===")
    print(f"Macro F1: {best_macro_f1:.4f}")
    print(f"Thresholds: {best_thresholds}")
    print(classification_report(true_labels, pred_binary, target_names=LABELS, zero_division=0))

    per_label = {}
    for i, l in enumerate(LABELS):
        f1 = f1_score(true_labels[:, i], pred_binary[:, i], zero_division=0)
        per_label[l] = round(f1, 4)

    # Log result
    run_id = f"xlmr-{args.mode}-lr{args.lr}-e{args.epochs}-seed{args.seed}"
    result = {
        "run_id": run_id,
        "date": datetime.now().isoformat(timespec="seconds"),
        "task": "hisemotions",
        "hypothesis": f"XLM-RoBERTa fine-tuned (mode={args.mode}) will capture contextual emotion signals better than TF-IDF",
        "model": args.model_name,
        "metric": "macro-f1",
        "score": round(best_macro_f1, 4),
        "per_label": per_label,
        "best_thresholds": best_thresholds,
        "best_epoch": best_epoch,
        "tier": "T3",
        "compute": {"instance": "local-m4", "gpu": "mps", "hours": 0, "cost_usd": 0.0},
        "config": {"lr": args.lr, "epochs": args.epochs, "batch_size": args.batch_size,
                   "seed": args.seed, "max_len": args.max_len, "mode": args.mode},
        "reproduce_cmd": f"python tasks/hisemotions/src/train_xlmr.py --mode {args.mode} --lr {args.lr} --epochs {args.epochs} --seed {args.seed}",
        "outcome": "",
        "next_hypothesis": "",
        "interrupt": False,
    }

    with open("tasks/hisemotions/experiments/results.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")

    print(f"\nResult logged. Run ID: {run_id}")


if __name__ == "__main__":
    main()
