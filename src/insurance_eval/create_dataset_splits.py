"""Group wording variants, reserve rare syntax, quarantine high-overlap rows."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

SEED = 117
STOP = set("i im id me my please can could would should do you we a an the to for of in with help need want like really kindly fucking".split())


def family(text):
    tokens = re.findall("[a-z0-9]+", text.lower().replace("'", ""))
    return " ".join(sorted(t for t in tokens if t not in STOP)) or " ".join(tokens)


def prepare():
    with open("data/raw/bitext_insurance.csv") as f:
        rows = list(csv.DictReader(f))
    texts = [r["instruction"] for r in rows]
    labels = [r["intent"] for r in rows]
    groups = [family(t) for t in texts]
    by_intent = defaultdict(list)
    for i, label in enumerate(labels):
        by_intent[label].append(i)
    rng = random.Random(SEED)
    intents = sorted(by_intent)
    assert len(intents) == 39
    dev_extra = set(rng.sample(intents, 22))
    val_extra = set(rng.sample(intents, 5))
    selected = {}
    used = set()
    counts = Counter(groups)
    for label in intents:
        ids = by_intent[label].copy()
        rng.shuffle(ids)
        for split, n in [("test", 10), ("phrasing", 4), ("reserve", 1),
                         ("dev", 2 + (label in dev_extra)), ("val", 5 + (label in val_extra))]:
            candidates = (i for i in ids if split != "phrasing" or counts[groups[i]] == 1)
            for _ in range(n):
                i = next(j for j in candidates if groups[j] not in used)
                used.add(groups[i])
                selected[i] = split

    # Corpus-wide features ONLY for leakage screening, never reused to train.
    features = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4),
                               dtype=np.float32).fit_transform(texts)
    held = sorted(selected)
    near = np.zeros(len(rows), dtype=bool)
    for k in range(0, len(held), 48):
        similarity = features @ features[held[k:k+48]].T
        near |= similarity.max(axis=1).toarray().ravel() >= 0.85
    splits = [selected.get(i, "quarantine" if g in used or near[i] else "train")
              for i, g in enumerate(groups)]
    manifest = dict(enumerate(splits))
    for folder in ("results/dataset", "data/processed"):
        Path(folder).mkdir(parents=True, exist_ok=True)
    Path("results/dataset/held_out_row_ids.json").write_text(json.dumps(
        {s: [i for i in held if selected[i] == s] for s in sorted(set(selected.values()))},
        indent=1) + "\n")
    Path("data/processed/row_splits.json").write_text(json.dumps(splits))
    report = dict(rows=len(rows), categories=len(set(r["category"] for r in rows)),
                  intent_counts=Counter(labels), distinct_questions=len(set(texts)),
                  distinct_responses=len(set(r["response"] for r in rows)),
                  families=len(counts), split_sizes=Counter(manifest.values()),
                  website_rows=sum("{{WEBSITE_URL}}" in r["response"] for r in rows))
    Path("results/dataset/dataset_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
    print(report["split_sizes"])


if __name__ == "__main__":
    prepare()
