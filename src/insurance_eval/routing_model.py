"""Learn action selection on earlier authored examples and train-only Bitext rows."""
from functools import lru_cache
import numpy as np
from sklearn.linear_model import LogisticRegression

from insurance_eval import routing_cases, routing_check
from insurance_eval.encode_questions import encode
from insurance_eval.router import Route, SYSTEMS, THRESHOLD
from insurance_eval.router_v2 import route as conservative


def fit(rows, train):
    examples = [(label, q) for groups in (routing_cases.GROUPS, routing_check.GROUPS)
                for label, questions in groups.items() for q in questions]
    selected = np.random.default_rng(117).choice(train, 100, replace=False)
    examples += [("routine", rows[i]["instruction"]) for i in selected]
    labels, questions = zip(*examples)
    model = LogisticRegression(C=10, class_weight="balanced", max_iter=300, random_state=117)
    model.fit(encode(questions), labels)
    return model


def bind(model, questions):
    """Precompute only input features. A new message is encoded on demand."""
    scores = dict(zip(questions, model.predict_proba(encode(questions)), strict=True))

    @lru_cache(maxsize=1024)
    def action(question):
        p = scores.get(question)
        if p is None:
            p = model.predict_proba(encode([question]))[0]
        return action_label(model, p)

    def decide(question, confidence, system, threshold=THRESHOLD):
        return combine(question, confidence, system, action(question), threshold)
    return decide


def action_label(model, p):
    if p[list(model.classes_).index("human")] >= .25:
        return "human"
    return model.classes_[p.argmax()]


def combine(question, confidence, system, label, threshold=THRESHOLD):
    rule = conservative(question, confidence, system, threshold)
    if rule.destination == "human":
        return rule
    if label == "human":
        return Route("human", "learned_review")
    if rule.destination == "clarify":
        return rule
    if label == "clarify":
        return Route("clarify", "learned_ambiguity")
    if label == "complex":
        return Route(SYSTEMS[system][1], "learned_complexity")
    return rule
