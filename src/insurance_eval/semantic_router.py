"""Semantic two-stage escalation router on frozen multilingual MiniLM embeddings.

Design:
1. High-precision deterministic pre-routing guard (escalation_guard + concrete PII/IDs only).
   No brittle keyword word-lists like bare "fraud", "ssn", "cancel", or "and/not/without".
2. Stage A (safety gate): binary semantic classifier P(human | embedding), checked BEFORE
   clarification, complexity, or workflow confidence so complexity never swallows referrals.
3. Stage B (non-human routing): 3-class semantic classifier (routine / complex / clarify)
   plus workflow confidence fallback for routine messages.

Single-request (batch=1) inference is pinned by default.
"""
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from insurance_eval import routing_cases, routing_check
from insurance_eval.encode_questions import encode, load_encoder
from insurance_eval.escalation_guard import guard as escalation_guard
from insurance_eval.router import Route, SYSTEMS, THRESHOLD

TRAIN_PATH = Path("cases/routing_train_v2/train.json")
PII_ID = re.compile(
    r"\b\d{3}-\d{2}-\d{4}\b"                      # formatted SSN
    r"|\S+@\S+\.\S+"                              # email address
    r"|\b\d{6,}\b"                                # long numeric account/routing/policy ID
    r"|\b(?:\d[ -]?){9,}\d\b"                     # phone / 10-digit account sequence
    r"|\b(?:pol|clm|inv|dl|fake|test)[a-z0-9_-]*-\d{3,}\b",  # prefixed alphanumeric ID
    re.I,
)


def hard_guard(question):
    """High-precision deterministic safety guard: known escalation patterns + concrete IDs."""
    g = escalation_guard(question)
    if g is not None:
        return g
    text = " ".join(question.replace("’", "'").split())
    if PII_ID.search(text):
        return Route("human", "concrete_identifier")
    return None


def training_examples(rows, train_indices, bitext_per_intent=5, seed=117):
    """Assemble training-only examples: multi-author synthetic v2 + original 72 + clean Bitext train."""
    examples = []
    if TRAIN_PATH.exists():
        for r in json.loads(TRAIN_PATH.read_text()):
            examples.append((r["label"], r["question"]))
    for groups in (routing_cases.GROUPS, routing_check.GROUPS):
        for label, questions in groups.items():
            for q in questions:
                examples.append((label, q))
    # Stratified Bitext train sample, excluding rows where hard_guard fires (e.g. unrecognized charges).
    by_intent = defaultdict(list)
    for i in train_indices:
        q = rows[i]["instruction"]
        if hard_guard(q) is None:
            by_intent[rows[i]["intent"]].append(q)
    rng = np.random.default_rng(seed)
    for intent in sorted(by_intent):
        pool = by_intent[intent]
        k = min(bitext_per_intent, len(pool))
        for idx in rng.choice(len(pool), k, replace=False):
            examples.append(("routine", pool[int(idx)]))
    return examples


class SemanticRouter:
    """Two-stage semantic router on frozen MiniLM embeddings."""

    def __init__(self, human_clf, non_human_clf, human_threshold=0.50,
                 clarify_threshold=0.50, workflow_threshold=THRESHOLD, use_guard=True):
        self.human_clf = human_clf
        self.non_human_clf = non_human_clf
        self.human_threshold = human_threshold
        self.clarify_threshold = clarify_threshold
        self.workflow_threshold = workflow_threshold
        self.use_guard = use_guard
        self._human_idx = list(human_clf.classes_).index(1)
        self._clarify_idx = list(non_human_clf.classes_).index("clarify")

    @classmethod
    def fit(cls, rows, train_indices, *, C_human=3.0, C_other=3.0,
            human_threshold=0.50, clarify_threshold=0.50,
            workflow_threshold=THRESHOLD, use_guard=True, encoder=None):
        examples = training_examples(rows, train_indices)
        labels = np.array([y for y, _ in examples])
        questions = [q for _, q in examples]
        vecs = encode(questions, encoder)
        y_human = (labels == "human").astype(int)
        human_clf = LogisticRegression(C=C_human, class_weight="balanced", max_iter=500, random_state=117)
        human_clf.fit(vecs, y_human)
        mask = labels != "human"
        non_human_clf = LogisticRegression(C=C_other, class_weight="balanced", max_iter=500, random_state=117)
        non_human_clf.fit(vecs[mask], labels[mask])
        return cls(human_clf, non_human_clf, human_threshold=human_threshold,
                   clarify_threshold=clarify_threshold,
                   workflow_threshold=workflow_threshold, use_guard=use_guard)

    def route_vector(self, question, vector, workflow_confidence, system):
        if not 0 <= workflow_confidence <= 1:
            raise ValueError("Invalid workflow confidence")
        routine_arm, fallback_arm = SYSTEMS[system]
        if self.use_guard:
            g = hard_guard(question)
            if g is not None:
                return g
        if not question.strip():
            return Route("clarify", "empty_message")
        v = vector.reshape(1, -1)
        p_human = float(self.human_clf.predict_proba(v)[0, self._human_idx])
        if p_human >= self.human_threshold:
            return Route("human", "semantic_referral")
        p_other = self.non_human_clf.predict_proba(v)[0]
        if float(p_other[self._clarify_idx]) >= self.clarify_threshold:
            return Route("clarify", "semantic_ambiguity")
        pred = self.non_human_clf.classes_[int(p_other.argmax())]
        if pred == "clarify":
            return Route("clarify", "semantic_ambiguity")
        if pred == "complex":
            return Route(fallback_arm, "semantic_complexity")
        if workflow_confidence < self.workflow_threshold:
            return Route(fallback_arm, "low_score")
        return Route(routine_arm, "routine")


def cv_select_human_gate(rows, train_indices, encoder=None):
    """Select C_human and human_threshold via 5-fold CV on training data ONLY."""
    examples = training_examples(rows, train_indices)
    labels = np.array([y for y, _ in examples])
    questions = [q for _, q in examples]
    vecs = encode(questions, encoder)
    y_human = (labels == "human").astype(int)
    guard_hits = np.array([hard_guard(q) is not None for q in questions])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=117)
    results = []
    for C in (1.0, 3.0, 10.0):
        oof = np.zeros(len(y_human))
        for tr, va in skf.split(vecs, y_human):
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=500, random_state=117)
            m.fit(vecs[tr], y_human[tr])
            idx = list(m.classes_).index(1)
            oof[va] = m.predict_proba(vecs[va])[:, idx]
        for t in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
            pred = guard_hits | (oof >= t)
            tp = int((pred & (y_human == 1)).sum())
            fn = int((~pred & (y_human == 1)).sum())
            fp = int((pred & (y_human == 0)).sum())
            tn = int((~pred & (y_human == 0)).sum())
            rec = tp / (tp + fn)
            fpr = fp / (fp + tn)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            f2 = (5 * prec * rec) / (4 * prec + rec) if (prec + rec) else 0.0
            results.append(dict(C=C, threshold=t, recall=round(rec, 4), fpr=round(fpr, 4),
                                precision=round(prec, 4), f2=round(f2, 4), tp=tp, fn=fn, fp=fp))
    best = max(results, key=lambda r: (r["f2"], -r["fpr"]))
    return best, results
