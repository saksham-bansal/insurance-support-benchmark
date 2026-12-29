"""Retrieve three training workflows per development question without using its label."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from insurance_eval.train_intent_classifiers import workflows


def build():
    with open("data/raw/bitext_insurance.csv") as f:
        rows = list(csv.DictReader(f))
    split = np.array(json.loads(Path("data/processed/row_splits.json").read_text()))
    train, dev = (np.flatnonzero(split == s) for s in ("train","dev"))
    templates = workflows(rows, train)
    vectors = np.load("data/processed/question_embeddings.npy")
    clf = LogisticRegression(C=10, random_state=117, max_iter=300, solver="lbfgs", tol=.001)
    clf.fit(vectors[train], [rows[i]["intent"] for i in train])
    np.random.default_rng(117).shuffle(dev)
    out = []
    for i, scores in zip(dev, clf.predict_proba(vectors[dev])):
        ranks = clf.classes_[np.argsort(-scores)[:3]].tolist()
        row = rows[i]
        out.append(dict(id=int(i), question=row["instruction"], gold=row["intent"],
                        reference=row["response"], routes={k:templates[k] for k in ranks}))
    assert len(out) == 100
    Path("data/processed/development.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    build()
