"""Freeze the independent escalation cases (v1) before any routing prediction.

Cases were written by two blind LLM authors from docs/escalation_spec.md only.
They never saw the guard, the routers or earlier routing examples. The evaluator
made no label edits. Labels are synthetic and are not human judgments.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from insurance_eval import routing_audit, routing_cases, routing_check
from insurance_eval.create_dataset_splits import family
from insurance_eval.stress_probe import PROBES

ROOT = Path("cases/escalation_v1")
AUTHORS = {"author_pro": "pro model, formal and varied register",
           "author_flash": "flash model, chat-style register"}
ACTIONS = {"routine", "complex", "clarify", "human"}
CATEGORIES = {"identity_misuse", "coverage_decision", "contract_change", "account_status", "sensitive_data"}
NEAR = 0.95  # cosine on frozen MiniLM embeddings


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(case):
    acc = case["acceptable"]
    if case["expected"] not in ACTIONS or not set(acc) <= ACTIONS or case["expected"] not in acc:
        raise ValueError(f"Bad labels: {case['question']}")
    if len(set(acc)) != len(acc):
        raise ValueError(f"Repeated acceptable action: {case['question']}")
    if (case["expected"] == "human") != (case["category"] in CATEGORIES):
        raise ValueError(f"Category mismatch: {case['question']}")


def prior_texts():
    """Every message already exposed to routing development or reserved for the final suite."""
    exposed = [q for groups in (routing_cases.GROUPS, routing_check.GROUPS, routing_audit.GROUPS)
               for qs in groups.values() for q in qs] + [p[1] for p in PROBES]
    stress = [r["question"] for r in json.loads(Path("data/processed/stress_draft.json").read_text())]
    with open("data/raw/bitext_insurance.csv") as f:
        bitext = [r["instruction"] for r in csv.DictReader(f)]
    return exposed, stress, bitext


def build():
    from insurance_eval.encode_questions import encode
    raw = []
    for author in AUTHORS:
        for i, c in enumerate(json.loads((ROOT/f"{author}.json").read_text()), 1):
            check(c)
            raw.append(dict(id=f"esc-{author.split('_')[1]}-{i:02}", author=author, **c))
    exposed, stress, bitext = prior_texts()
    blocked = {"exposed_routing": {family(t) for t in exposed},
               "stress_draft": {family(t) for t in stress},
               "bitext_any_split": {family(t) for t in bitext}}
    vec = encode([c["question"] for c in raw])
    prior_vec = encode(exposed + stress)
    kept, dropped, seen = [], [], {}
    for c, v in zip(raw, vec, strict=True):
        f = family(c["question"])
        reason = next((k for k, fams in blocked.items() if f in fams), None)
        if reason is None and f in seen:
            reason = f"same_family_as:{seen[f]}"
        if reason is None:
            sims = prior_vec @ v
            if sims.max() >= NEAR:
                reason = "near_duplicate_of_prior"
        if reason is None and kept:
            sims = np.array([vec[raw.index(k)] @ v for k in kept])
            if sims.max() >= NEAR:
                reason = f"near_duplicate_of:{kept[int(sims.argmax())]['id']}"
        if reason:
            dropped.append(dict(id=c["id"], reason=reason))
            continue
        seen[f] = c["id"]
        kept.append(c)
    out = ROOT/"cases.json"
    out.write_text(json.dumps(kept, indent=1, ensure_ascii=False)+"\n")
    count = lambda key: {k: sum(c[key] == k for c in kept) for k in sorted({c[key] or "none" for c in kept} - {"none"})}
    manifest = dict(
        version="escalation_v1", n=len(kept), dropped=dropped, near_duplicate_cosine=NEAR,
        sampling="none; all authored cases kept unless dropped above",
        authors=AUTHORS, label_edits_by_evaluator=0,
        expected=count("expected"), human_categories=count("category"),
        multi_acceptable=sum(len(c["acceptable"]) > 1 for c in kept),
        sha256=dict(cases=sha(out), spec=sha("docs/escalation_spec.md"),
                    **{a: sha(ROOT/f"{a}.json") for a in AUTHORS},
                    guard_at_freeze=sha("src/insurance_eval/escalation_guard.py")),
        note="Synthetic author labels. Not human or expert judgments. Exposed after first evaluation.")
    (ROOT/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({k: manifest[k] for k in ("n", "expected", "human_categories", "multi_acceptable")}),
          "dropped", len(dropped))
    return manifest


if __name__ == "__main__":
    build()
