"""
HISEMOTIONS 2026 — GPT-5.4 prompt-based multi-label emotion classification.
Uses few-shot examples from dev set to classify test set.
Run: python3 tasks/hisemotions/src/classify_gpt.py
"""
import os
import csv
import json
import time
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from openai import OpenAI
from sklearn.metrics import f1_score, classification_report

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
MODEL = "gpt-5.4"

LABELS = ["anger", "fear", "joy", "sadness", "surprise", "hope"]
DATA_DIR = Path("tasks/hisemotions/data")

def load_data(path):
    df = pd.read_csv(path, encoding="utf-8-sig").dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    for l in LABELS:
        df[l] = df[l].fillna(0).astype(int)
    return df


def build_system_prompt(dev_df):
    """Build system prompt with examples from dev set — pick 2 clear examples per emotion."""
    examples = []
    for label in LABELS:
        positives = dev_df[dev_df[label] == 1].head(2)
        for _, row in positives.iterrows():
            active = [l for l in LABELS if row[l] == 1]
            examples.append(f'Text: "{row["text"][:200]}"\nEmotions: {", ".join(active)}')

    # Also add 2 neutral examples
    neutral = dev_df[dev_df[LABELS].sum(axis=1) == 0].head(2)
    for _, row in neutral.iterrows():
        examples.append(f'Text: "{row["text"][:200]}"\nEmotions: none')

    examples_str = "\n\n".join(examples)

    return f"""You are an expert in detecting emotions in 16th-17th century Spanish letters (Early Modern Spanish).

Given a text fragment from a historical Spanish letter, identify which emotions are expressed.
The possible emotions are: anger, fear, joy, sadness, surprise, hope.
A text can express multiple emotions or none at all.

Important guidelines:
- These are historical texts with archaic spelling and grammar
- "VM" = "Vuestra Merced" (Your Grace), a form of address
- Look for emotional content, not just emotional words
- Courtesy formulas like "beso las manos" are conventional, not necessarily joyful
- Letters discussing death, illness, or loss often express sadness and/or fear
- Requests for help or divine intervention often express hope
- Complaints about injustice or mistreatment often express anger
- Texts can be neutral (no emotion) — this is common

Here are examples of how to classify:

{examples_str}

Respond with ONLY the emotion labels separated by commas, or "none" if no emotions are detected.
Do not explain your reasoning."""


def classify_text(text, system_prompt):
    """Classify a single text."""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Classify the emotions in this text:\n\n{text}"},
            ],
            temperature=0.0,
            max_completion_tokens=50,
        )
        return response.choices[0].message.content.strip().lower()
    except Exception as e:
        print(f"  Error: {e}")
        time.sleep(2)
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Classify the emotions in this text:\n\n{text}"},
                ],
                temperature=0.0,
                max_completion_tokens=50,
            )
            return response.choices[0].message.content.strip().lower()
        except:
            return "none"


def parse_response(response_text):
    """Parse GPT response into binary label vector."""
    labels = np.zeros(len(LABELS), dtype=int)
    response_text = response_text.lower().strip()
    if response_text == "none" or response_text == "neutral":
        return labels
    for i, label in enumerate(LABELS):
        if label in response_text:
            labels[i] = 1
    return labels


def main():
    print(f"HISEMOTIONS GPT-5.4 Classification")
    print(f"Model: {MODEL}")
    start_time = datetime.now()

    # Load data
    dev_df = load_data(DATA_DIR / "dev" / "dev.csv")
    test_df = load_data(DATA_DIR / "test" / "test.csv")
    print(f"Dev: {len(dev_df)}, Test: {len(test_df)}")

    # Build prompt
    system_prompt = build_system_prompt(dev_df)

    # First evaluate on dev to calibrate
    print("\n=== Dev Set Evaluation ===")
    dev_preds = []
    for i, (_, row) in enumerate(dev_df.iterrows()):
        response = classify_text(row["text"], system_prompt)
        pred = parse_response(response)
        dev_preds.append(pred)
        if (i + 1) % 50 == 0:
            print(f"  Dev: {i+1}/{len(dev_df)}")

    dev_preds = np.array(dev_preds)
    dev_labels = dev_df[LABELS].values
    dev_f1 = f1_score(dev_labels, dev_preds, average="macro", zero_division=0)
    print(f"Dev Macro-F1: {dev_f1:.4f}")
    print(classification_report(dev_labels, dev_preds, target_names=LABELS, zero_division=0))

    # Now test set
    print("\n=== Test Set Evaluation ===")
    test_preds = []
    for i, (_, row) in enumerate(test_df.iterrows()):
        response = classify_text(row["text"], system_prompt)
        pred = parse_response(response)
        test_preds.append(pred)
        if (i + 1) % 50 == 0:
            print(f"  Test: {i+1}/{len(test_df)}")

    test_preds = np.array(test_preds)
    test_labels = test_df[LABELS].values
    test_f1 = f1_score(test_labels, test_preds, average="macro", zero_division=0)
    print(f"Test Macro-F1: {test_f1:.4f}")
    print(classification_report(test_labels, test_preds, target_names=LABELS, zero_division=0))

    per_label = {}
    for i, l in enumerate(LABELS):
        f1 = f1_score(test_labels[:, i], test_preds[:, i], zero_division=0)
        per_label[l] = round(f1, 4)

    # Save submission
    submission = test_df[["text"]].copy()
    for i, l in enumerate(LABELS):
        submission[l] = test_preds[:, i]
    submission.to_csv("tasks/hisemotions/results/submission_gpt54.csv", index=False, encoding="utf-8-sig")

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds() / 3600

    # Log result
    result = {
        "run_id": "gpt54-fewshot-v1",
        "date": datetime.now().isoformat(timespec="seconds"),
        "task": "hisemotions",
        "hypothesis": "GPT-5.4 with few-shot examples from dev will handle distribution shift better than fine-tuned XLM-R, especially for rare classes",
        "model": MODEL,
        "metric": "macro-f1",
        "score": round(test_f1, 4),
        "score_dev": round(dev_f1, 4),
        "per_label": per_label,
        "tier": "T3",
        "compute": {"instance": "openai-api", "gpu": "N/A", "hours": round(duration, 2), "cost_usd": 0},
        "config": {"temperature": 0.0, "few_shot": "2 per emotion + 2 neutral from dev"},
        "reproduce_cmd": "python3 tasks/hisemotions/src/classify_gpt.py",
        "outcome": f"Test macro-F1: {test_f1:.4f} (dev: {dev_f1:.4f})",
        "next_hypothesis": "",
        "interrupt": test_f1 > 0.43 or test_f1 < 0.20,
    }
    with open("tasks/hisemotions/experiments/results.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")

    print(f"\nResult logged. Duration: {duration:.2f} hours")


if __name__ == "__main__":
    main()
