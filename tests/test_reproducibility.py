import csv
import json
from collections import Counter
from pathlib import Path
import unittest

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from insurance_eval.train_intent_classifiers import workflows
from insurance_eval.create_dataset_splits import family


class Reproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open("data/raw/bitext_insurance.csv") as f:
            cls.rows = list(csv.DictReader(f))
        cls.split = np.array(json.loads(Path("data/processed/row_splits.json").read_text()))
        cls.train = np.flatnonzero(cls.split == "train")
        cls.held = np.flatnonzero(~np.isin(cls.split, ["train", "quarantine"]))

    def test_counts(self):
        self.assertEqual(len(self.rows), len(self.split))
        self.assertEqual(Counter(self.split), dict(train=31833, quarantine=6282, test=390,
                                                    phrasing=156, dev=100, val=200, reserve=39))
        for name, n in [("test", 10), ("phrasing", 4), ("reserve", 1)]:
            counts = Counter(self.rows[i]["intent"] for i in np.flatnonzero(self.split == name))
            self.assertEqual(len(counts), 39)
            self.assertEqual(set(counts.values()), {n})

    def test_families(self):
        keys = [family(r["instruction"]) for r in self.rows]
        held = {keys[i] for i in self.held}
        self.assertEqual(len(held), len(self.held))
        self.assertTrue(held.isdisjoint(keys[i] for i in self.train))

    def test_overlap(self):
        x = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4),
                            dtype=np.float32).fit_transform(r["instruction"] for r in self.rows)
        train = x[self.train]
        for start in range(0, len(self.held), 32):
            self.assertLess((train @ x[self.held[start:start+32]].T).max(), 0.85)

    def test_templates(self):
        library = workflows(self.rows, self.train)
        self.assertEqual(len(library), 39)
        self.assertTrue(set(library.values()).issubset({self.rows[i]["response"] for i in self.train}))

    def test_validation_predictions(self):
        for name in ["tfidf", "embedding"]:
            path = Path(f"data/predictions/{name}_validation.jsonl")
            if name == "embedding" and not path.exists():
                continue
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r["id"] for r in records], list(np.flatnonzero(self.split == "val")))
            self.assertTrue(all(r["response"] and 0 <= r["confidence"] <= 1 for r in records))
            correct = sum(r["intent"] == self.rows[r["id"]]["intent"] for r in records)
            self.assertAlmostEqual(correct / 200, json.loads(Path(f"results/validation/{name}_intent_metrics.json").read_text())["accuracy"])
