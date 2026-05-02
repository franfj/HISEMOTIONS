"""HISEMOTIONS — multi-LLM classifier (OpenAI direct or via OpenRouter).

Same prompt as classify_gpt.py (proven 0.62 dev / 0.52 test with GPT-5.4).
Pick provider with --provider {openai,openrouter}. If --provider openai,
--model is e.g. "gpt-5.4"; if --provider openrouter, "openai/gpt-5.4" etc.

Outputs: tasks/hisemotions/results/preds_{tag}_{split}.csv (6 binary columns).
"""
import argparse, os, re, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

# Lightweight .env loader (no external dep)
def _load_env(path: str = ".env"):
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

_load_env("/Users/franfj/Desktop/IBERLEF/.env")

LABELS = ["anger", "fear", "joy", "sadness", "surprise", "hope"]
DATA_DIR = Path("tasks/hisemotions/data")
RESULTS_DIR = Path("tasks/hisemotions/results")
RESULTS_DIR.mkdir(exist_ok=True)


def load_split(split: str) -> pd.DataFrame:
    path = DATA_DIR / f"{split}/{split}.csv"
    df = pd.read_csv(path, encoding="utf-8-sig").dropna(subset=["text"])
    df = df[df["text"].astype(str).str.strip() != ""].reset_index(drop=True)
    for l in LABELS:
        if l in df.columns:
            df[l] = df[l].fillna(0).astype(int)
    return df


def build_system_prompt(dev_df: pd.DataFrame) -> str:
    """Same construction as classify_gpt.py — 2 positives per emotion + 2 neutrals."""
    examples = []
    for label in LABELS:
        pos = dev_df[dev_df[label] == 1].head(2)
        for _, row in pos.iterrows():
            active = [l for l in LABELS if row[l] == 1]
            examples.append(f'Text: "{str(row["text"])[:200]}"\nEmotions: {", ".join(active)}')
    neutral = dev_df[dev_df[LABELS].sum(axis=1) == 0].head(2)
    for _, row in neutral.iterrows():
        examples.append(f'Text: "{str(row["text"])[:200]}"\nEmotions: none')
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


def parse_response(content: str) -> dict:
    """Robust label parser. Returns dict {label: 0/1}."""
    out = {l: 0 for l in LABELS}
    if not content:
        return out
    text = content.strip().lower()
    # Strip JSON brackets if wrapped
    text = text.replace("{", " ").replace("}", " ").replace('"', " ")
    if "none" in text and not any(l in text for l in LABELS):
        return out
    for l in LABELS:
        # word-boundary match
        if re.search(rf"\b{l}\b", text):
            out[l] = 1
    return out


def call_openrouter(model: str, system_prompt: str, user_text: str, retries: int = 5) -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Classify the emotions in this text:\n\n{user_text}"},
        ],
        "temperature": 0.0,
        "max_tokens": 400,
    }
    if model.startswith("openai/gpt-5"):
        payload["reasoning"] = {"effort": "minimal"}
    for attempt in range(retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=90)
            if r.status_code == 200:
                content = r.json().get("choices", [{}])[0].get("message", {}).get("content", "") or ""
                if not content.strip() and attempt < retries - 1:
                    time.sleep(1.5 ** attempt)
                    continue
                return content
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 ** attempt)
                continue
            return ""
        except Exception:
            time.sleep(2 ** attempt)
    return ""


_openai_client = None
def _get_openai():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _openai_client


def call_openai(model: str, system_prompt: str, user_text: str, retries: int = 5) -> str:
    client = _get_openai()
    kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Classify the emotions in this text:\n\n{user_text}"},
        ],
    )
    if model.startswith("gpt-5"):
        # GPT-5.x only supports default temperature (1) and limited reasoning_effort values.
        kwargs["max_completion_tokens"] = 400
        kwargs["seed"] = 42
    else:
        kwargs["temperature"] = 0.0
        kwargs["max_tokens"] = 200
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(**kwargs)
            content = (r.choices[0].message.content or "")
            if not content.strip() and attempt < retries - 1:
                time.sleep(1.5 ** attempt)
                continue
            return content
        except Exception as e:
            msg = str(e)
            if "rate" in msg.lower() or "429" in msg or "timeout" in msg.lower():
                time.sleep(2 ** attempt)
                continue
            if attempt < retries - 1:
                time.sleep(1.5 ** attempt)
                continue
            return ""
    return ""


def classify_one(provider: str, model: str, system_prompt: str, text: str) -> dict:
    if provider == "openai":
        raw = call_openai(model, system_prompt, text)
    else:
        raw = call_openrouter(model, system_prompt, text)
    return parse_response(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["openai", "openrouter"], default="openai")
    ap.add_argument("--model", required=True,
                    help="Model id (e.g. gpt-5.4 for openai, openai/gpt-5.4 for openrouter)")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    dev = load_split("dev")
    target = load_split(args.split)
    if args.limit:
        target = target.head(args.limit)

    sys_prompt = build_system_prompt(dev)
    safe = re.sub(r"[^A-Za-z0-9]+", "_", args.model).strip("_")
    tag = args.tag or safe
    out_path = RESULTS_DIR / f"preds_{tag}_{args.split}.csv"
    print(f"Model: {args.model} | split={args.split} | n={len(target)} | -> {out_path}")

    rows = [None] * len(target)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(classify_one, args.provider, args.model, sys_prompt, str(r["text"])): i
                for i, (_, r) in enumerate(target.iterrows())}
        done = 0
        for f in as_completed(futs):
            i = futs[f]
            rows[i] = f.result()
            done += 1
            if done % 50 == 0 or done == len(target):
                rate = done / max(1, time.time() - t0)
                eta = (len(target) - done) / max(1e-3, rate)
                print(f"  {done}/{len(target)}  {rate:.1f}/s  eta={eta:.0f}s", flush=True)
                # Periodic checkpoint
                ck = pd.DataFrame([rows[j] or {l: 0 for l in LABELS}
                                   for j in range(len(target))])
                ck.insert(0, "text", target["text"].values)
                ck.to_csv(out_path, index=False)

    final = pd.DataFrame(rows)
    final.insert(0, "text", target["text"].values)
    final.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")

    # Quick eval if labels present
    if all(l in target.columns for l in LABELS):
        from sklearn.metrics import f1_score
        y_true = target[LABELS].values
        y_pred = final[LABELS].values
        macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
        per = {l: f1_score(target[l].values, final[l].values, zero_division=0)
               for l in LABELS}
        print(f"\n=== {tag} on {args.split} ===")
        print(f"  macro-F1: {macro:.4f}")
        for l, v in per.items():
            print(f"  {l}: {v:.4f}")


if __name__ == "__main__":
    main()
