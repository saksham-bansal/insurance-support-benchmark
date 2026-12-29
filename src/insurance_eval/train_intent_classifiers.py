"""Validation only. The final evaluation stays sealed."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from insurance_eval.create_dataset_splits import SEED


def workflows(rows, train):
    # Shortest representative with the modal placeholder set per intent.
    candidates = {}
    for i in train:
        row = rows[i]
        response = row["response"]
        slots = tuple(sorted(set(re.findall(r"{{(.*?)}}", response))))
        candidates.setdefault(row["intent"], {}).setdefault(slots, []).append(response)
    result = {}
    for label, variants in candidates.items():
        choices = max(variants.values(), key=len)
        result[label] = min(choices, key=len)
    return result


def fit_predict(name, questions=None):
    with open("data/raw/bitext_insurance.csv") as f:
        rows = list(csv.DictReader(f))
    split = np.array(json.loads(Path("data/processed/row_splits.json").read_text()))
    train, val = (np.flatnonzero(split == s) for s in ("train", "val"))
    labels = np.array([r["intent"] for r in rows])
    if name == "tfidf":
        words = np.array([r["instruction"] for r in rows])
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        x = vectorizer.fit_transform(words[train])
        v = vectorizer.transform(words[val] if questions is None else questions)
    else:
        vectors = np.load("data/processed/question_embeddings.npy")
        x, v = vectors[train], vectors[val]
        if questions is not None:
            from insurance_eval.encode_questions import encode
            v = encode(questions)
    model = LogisticRegression(C=10, random_state=SEED, max_iter=300, solver="saga" if name == "tfidf" else "lbfgs", tol=0.001)
    model.fit(x, labels[train])
    probs = model.predict_proba(v)
    pred = model.classes_[probs.argmax(axis=1)]
    return pred, probs, model, rows, train, val, labels


def run(name):
    pred, probs, model, rows, train, val, labels = fit_predict(name)
    templates = workflows(rows, train)
    truth = labels[val]
    summary = dict(system=name, split="val", n=len(val), iterations=int(model.n_iter_[0]),
                   accuracy=float(accuracy_score(truth, pred)), macro_f1=float(f1_score(truth, pred, average="macro")),
                   errors=Counter(f"{a} -> {b}" for a, b in zip(truth, pred) if a != b))
    print(summary)
    for folder in ("results/validation", "data/predictions"):
        Path(folder).mkdir(parents=True, exist_ok=True)
    Path(f"results/validation/{name}_intent_metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    with open(f"data/predictions/{name}_validation.jsonl", "w") as out:
        for i, label, score in zip(val, pred, probs.max(axis=1)):
            out.write(json.dumps(dict(id=int(i), question=rows[i]["instruction"], intent=label,
                                      confidence=float(score), response=templates[label]))+"\n")


if __name__ == "__main__":
    assert sys.argv[1] in ("tfidf", "embedding")
    run(sys.argv[1])
