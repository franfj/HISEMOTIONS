"""HISEMOTIONS — multi-LLM ensemble with class-specific merge rules.

Loads per-model binary predictions (text + 6 emotion cols), tunes a per-class
merge rule on dev to maximize macro-F1, applies to test.

Per-class rules considered:
  - any (union: positive if any model says yes)
  - all (intersection: positive if all models say yes)
  - majority (>=2/3 models say yes)
  - single model (best single source)

Usage:
  python3 ensemble.py --models gpt54,claude,llama --split dev    # tune
  python3 ensemble.py --models gpt54,claude,llama --split test   # apply tuned
"""
import argparse, itertools, json
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import f1_score

LABELS = ["anger", "fear", "joy", "sadness", "surprise", "hope"]
RESULTS_DIR = Path("tasks/hisemotions/results")
DATA_DIR = Path("tasks/hisemotions/data")

MODEL_TAGS = {
    "gpt54":  "gpt54",
    "gpt55":  "gpt55",
    "v3":     "planc_v3",
    "planb":  "planb",
}


def load_pred(tag: str, split: str) -> pd.DataFrame:
    p = RESULTS_DIR / f"preds_{tag}_{split}.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing predictions: {p}")
    return pd.read_csv(p)


def load_gold(split: str) -> pd.DataFrame:
    p = DATA_DIR / f"{split}/{split}.csv"
    df = pd.read_csv(p, encoding="utf-8-sig").dropna(subset=["text"])
    df = df[df["text"].astype(str).str.strip() != ""].reset_index(drop=True)
    for l in LABELS:
        df[l] = df[l].fillna(0).astype(int)
    return df


def stack_preds(model_keys, split: str, ref_texts):
    """Returns dict[model_key] -> np.array (n, 6) aligned with ref_texts."""
    by_text = {}
    for mk in model_keys:
        tag = MODEL_TAGS[mk]
        df = load_pred(tag, split)
        # ensure column order
        for l in LABELS:
            if l not in df.columns:
                df[l] = 0
        # Index by text to align
        df = df.set_index("text")
        df = df[~df.index.duplicated(keep="first")]
        rows = []
        for t in ref_texts:
            if t in df.index:
                rows.append([int(df.loc[t, l]) for l in LABELS])
            else:
                rows.append([0] * len(LABELS))
        by_text[mk] = np.array(rows, dtype=int)
    return by_text


def apply_rule(per_model: dict, rule_per_label: dict) -> np.ndarray:
    """rule_per_label: {label_name: ('any'|'all'|'majority'|<single_model_key>)}"""
    n = next(iter(per_model.values())).shape[0]
    out = np.zeros((n, len(LABELS)), dtype=int)
    for ci, l in enumerate(LABELS):
        rule = rule_per_label.get(l, "majority")
        cols = np.stack([per_model[mk][:, ci] for mk in per_model], axis=1)
        if rule == "any":
            out[:, ci] = (cols.sum(axis=1) >= 1).astype(int)
        elif rule == "all":
            out[:, ci] = (cols.sum(axis=1) == cols.shape[1]).astype(int)
        elif rule == "majority":
            out[:, ci] = (cols.sum(axis=1) >= (cols.shape[1] // 2 + 1)).astype(int)
        elif rule.startswith("only:"):
            mk = rule.split(":", 1)[1]
            out[:, ci] = per_model[mk][:, ci]
        else:
            # interpret as single model key
            out[:, ci] = per_model[rule][:, ci]
    return out


def tune_per_class(per_model: dict, y_true: np.ndarray, model_keys: list) -> dict:
    """For each class, pick the rule with max F1 on dev."""
    rules = ["any", "all", "majority"] + [mk for mk in model_keys]
    best = {}
    log = {}
    for ci, l in enumerate(LABELS):
        cands = []
        for r in rules:
            tmp_rule = {ll: "majority" for ll in LABELS}
            tmp_rule[l] = r
            pred = apply_rule(per_model, tmp_rule)
            f1 = f1_score(y_true[:, ci], pred[:, ci], zero_division=0)
            cands.append((f1, r))
        cands.sort(reverse=True)
        best[l] = cands[0][1]
        log[l] = cands
    return best, log


def report(y_true, y_pred, label="run"):
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"\n=== {label} ===")
    print(f"  macro-F1: {macro:.4f}")
    for ci, l in enumerate(LABELS):
        print(f"  {l}: {f1_score(y_true[:, ci], y_pred[:, ci], zero_division=0):.4f}  (pos={y_pred[:, ci].sum()}/{len(y_pred)})")
    return macro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt54,claude,llama")
    ap.add_argument("--split", choices=["dev", "test", "both"], default="both")
    ap.add_argument("--rule_json", default=None,
                    help="Apply pre-tuned rule (overrides tuning).")
    ap.add_argument("--save_rule", default=str(RESULTS_DIR / "ensemble_rule.json"))
    ap.add_argument("--out_test", default=str(RESULTS_DIR / "submission_ensemble_v1.csv"))
    args = ap.parse_args()

    model_keys = args.models.split(",")
    print(f"Models: {model_keys}")

    # Load dev
    dev = load_gold("dev")
    dev_per = stack_preds(model_keys, "dev", dev["text"].tolist())
    y_dev = dev[LABELS].values

    # Per-model dev scores
    print("\n=== Individual model dev scores ===")
    for mk in model_keys:
        macro = f1_score(y_dev, dev_per[mk], average="macro", zero_division=0)
        per_class = [f1_score(y_dev[:, i], dev_per[mk][:, i], zero_division=0) for i in range(len(LABELS))]
        print(f"  {mk}: macro={macro:.4f}  ({', '.join(f'{l}={v:.2f}' for l,v in zip(LABELS, per_class))})")

    # Tune rule
    if args.rule_json and Path(args.rule_json).exists():
        rule = json.loads(Path(args.rule_json).read_text())
        print(f"\nLoaded rule from {args.rule_json}: {rule}")
    else:
        rule, log = tune_per_class(dev_per, y_dev, model_keys)
        print(f"\nTuned rule: {rule}")
        Path(args.save_rule).write_text(json.dumps(rule, indent=2))
        print(f"Saved rule -> {args.save_rule}")

    # Apply rule on dev
    pred_dev = apply_rule(dev_per, rule)
    report(y_dev, pred_dev, "ensemble on DEV")

    if args.split in ("test", "both"):
        test = load_gold("test")
        test_per = stack_preds(model_keys, "test", test["text"].tolist())
        pred_test = apply_rule(test_per, rule)

        # Save in submission format
        out = pd.DataFrame(pred_test, columns=LABELS)
        out.insert(0, "text", test["text"].values)
        Path(args.out_test).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out_test, index=False)
        print(f"\nSaved {args.out_test} ({len(out)} rows)")
        for l in LABELS:
            print(f"  {l}: {pred_test[:, LABELS.index(l)].sum()} positives")


if __name__ == "__main__":
    main()
