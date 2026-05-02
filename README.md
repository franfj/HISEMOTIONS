# HISEMOTIONS @ IberLEF 2026

Source code, predictions and reproduction recipe for our submission to the
[HISEMOTIONS 2026](https://github.com/albinasarymsakova/HISEMOTIONS_2026)
shared task at IberLEF 2026.

The task is multi-label emotion detection on short fragments from
sixteenth- and seventeenth-century Spanish private correspondence. The label
inventory comprises six emotions in the Ekman tradition (anger, fear, joy,
sadness, surprise, hope) and a residual `Nuetral/unclear` class for fragments
that carry no detectable emotional content.

## Submitted system

A label-wise binary intersection of two prompted large language models:

```
y_e = 1   iff   GPT-5.4(text)[e] = 1   AND   GPT-5.5(text)[e] = 1
```

with no per-class thresholds, no learned weights, no development-set tuning.
Both models receive the same five-shot system prompt drawn from the
human-annotated development set.

The final submission scored **0.5775** macro-F1 on the official test set and
ranked **first** on the leaderboard at submission time. The intersection
decisively outperformed several more elaborate alternatives we evaluated,
including a per-class development-tuned three-LLM ensemble and a
meta-prompted variant trained on the development set's hard cases; both
overfitted the small (425-instance) development partition.

## Repository layout

```
src/
  classify_gpt.py           Five-shot GPT-5.4 baseline (used as one voter)
  classify_openrouter.py    Multi-LLM driver (used to call GPT-5.5)
  ensemble.py               Label-wise intersection logic
  baseline_tfidf.py         TF-IDF + logistic-regression baseline
  train_xlmr.py             Fine-tuned XLM-RoBERTa baseline
  evaluate_test.py          Local evaluation against gold labels
release/
  predictions.csv           Test predictions of the submitted system
  submission.zip            Submission archive uploaded to CodaBench
README.md
requirements.txt
LICENSE
```

## Reproducing the submission

The dataset is not redistributed here. Place the official splits in
`data/{train,dev,test}/{train,dev,test}.csv`.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...

# Run GPT-5.4 with the five-shot prompt
python src/classify_gpt.py --split test --out predictions/gpt54.csv

# Run GPT-5.5 with the same prompt
python src/classify_openrouter.py --provider openai --model gpt-5.5 --split test --tag gpt55

# Take the label-wise intersection
python src/ensemble.py --models gpt54,gpt55 --rule_json rules/intersect.json \
    --split test --out_test release/predictions.csv
```

## Citation

If you use this code, please cite the system description paper.

```bibtex
@inproceedings{rodrigogines2026hisemotions,
  author    = {Rodrigo-Gin{\'e}s, Francisco-Javier and Chamorro-Padial, Jorge},
  title     = {{An Agentic Multi-LLM Intersection Approach to Historical
               Spanish Emotion Detection at IberLEF 2026}},
  booktitle = {Proceedings of the Iberian Languages Evaluation Forum
               (IberLEF 2026), co-located with SEPLN 2026, CEUR-WS.org},
  year      = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
