"""Change only template selection. Retain the original MiniLM intent prediction."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

from insurance_eval.train_intent_classifiers import workflows


def product(text):
    hits = set(re.findall(r"\b(auto|car|automobile|vehicle|health|medical|life|pet|home|travel)\b",text.lower()))
    aliases = {"car":"auto","automobile":"auto","vehicle":"auto","medical":"health"}
    hits = {aliases.get(x,x) for x in hits}
    return next(iter(hits)) if len(hits)==1 else None


def adapt(cases):
    with open("data/raw/bitext_insurance.csv") as f:
        rows = list(csv.DictReader(f))
    split = json.loads(Path("data/processed/row_splits.json").read_text())
    groups = defaultdict(list)
    for i, s in enumerate(split):
        if s != "train":
            continue
        key = product(rows[i]["instruction"])
        if key and product(rows[i]["response"].replace("_"," ")) == key:
            groups[key].append(i)
    library = {k:workflows(rows, ids) for k,ids in groups.items()}
    for case in cases:
        key = product(case["question"])
        label = next(iter(case["routes"]))
        if label in library.get(key, {}):
            case["routes"][label] = library[key][label]
