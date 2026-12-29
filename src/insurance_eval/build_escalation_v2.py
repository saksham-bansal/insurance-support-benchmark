"""Freeze the fresh blind confirmation set (escalation_v2) before any prediction.

Cases were written by three blind LLM authors from docs/escalation_spec.md only.
Strictly separated from routing_train_v2, escalation_v1, all Phase C routing sets,
PROBES, stress_draft, and all Bitext rows by normalized family and MiniLM cosine < 0.92.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from insurance_eval import routing_audit, routing_cases, routing_check
from insurance_eval.build_escalation_cases import check, sha
from insurance_eval.create_dataset_splits import family
from insurance_eval.stress_probe import PROBES

ROOT = Path("cases/escalation_v2")
AUTHORS = {
    "confirm_formal": "pro model, formal/detailed narratives",
    "confirm_casual": "flash model, chat-box/casual/typos",
    "confirm_hinglish": "flash model, Indian English/Hinglish/negations",
}
PRIOR_COSINE = 0.92
SELF_COSINE = 0.95


def prior_pools():
    train_v2 = [r["question"] for r in json.loads(Path("cases/routing_train_v2/train.json").read_text())]
    esc_v1 = [c["question"] for c in json.loads(Path("cases/escalation_v1/cases.json").read_text())]
    exposed = [q for groups in (routing_cases.GROUPS, routing_check.GROUPS, routing_audit.GROUPS)
               for qs in groups.values() for q in qs] + [p[1] for p in PROBES]
    stress = [r["question"] for r in json.loads(Path("data/processed/stress_draft.json").read_text())]
    with open("data/raw/bitext_insurance.csv") as f:
        bitext = [r["instruction"] for r in csv.DictReader(f)]
    fams = {
        "routing_train_v2": {family(t) for t in train_v2},
        "escalation_v1": {family(t) for t in esc_v1},
        "exposed_routing": {family(t) for t in exposed},
        "stress_draft": {family(t) for t in stress},
        "bitext_any_split": {family(t) for t in bitext},
    }
    return fams, train_v2 + esc_v1 + exposed + stress


def build():
    from insurance_eval.encode_questions import encode
    raw = []
    for author in AUTHORS:
        for i, c in enumerate(json.loads((ROOT / f"{author}.json").read_text()), 1):
            check(c)
            raw.append(dict(id=f"esc2-{author.split('_')[1]}-{i:03}", author=author, **c))
    fams, prior_texts = prior_pools()
    vec = encode([c["question"] for c in raw])
    prior_vec = encode(prior_texts)
    kept, kept_vecs, dropped, seen = [], [], [], {}
    for c, v in zip(raw, vec, strict=True):
        f = family(c["question"])
        reason = next((k for k, s in fams.items() if f in s), None)
        if reason is None and f in seen:
            reason = f"same_family_as:{seen[f]}"
        if reason is None and float((prior_vec @ v).max()) >= PRIOR_COSINE:
            reason = "near_duplicate_of_prior_or_train"
        if reason is None and kept_vecs:
            sims = np.vstack(kept_vecs) @ v
            if float(sims.max()) >= SELF_COSINE:
                reason = f"near_duplicate_of:{kept[int(sims.argmax())]['id']}"
        if reason:
            dropped.append(dict(id=c["id"], reason=reason))
            continue
        seen[f] = c["id"]
        kept.append(c)
        kept_vecs.append(v)
    out = ROOT / "cases.json"
    out.write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
    counts = lambda key: {k: sum(c[key] == k for c in kept) for k in sorted({c[key] for c in kept if c[key]})}
    manifest = dict(
        version="escalation_v2", n=len(kept), dropped=len(dropped), dropped_details=dropped,
        prior_cosine=PRIOR_COSINE, self_cosine=SELF_COSINE,
        authors=AUTHORS, label_edits_by_evaluator=0,
        expected=counts("expected"), human_categories=counts("category"),
        strict_human=sum(c["acceptable"] == ["human"] for c in kept),
        non_human=sum("human" not in c["acceptable"] for c in kept),
        multi_acceptable=sum(len(c["acceptable"]) > 1 for c in kept),
        sha256=dict(
            cases=sha(out), spec=sha("docs/escalation_spec.md"),
            **{a: sha(ROOT / f"{a}.json") for a in AUTHORS},
            semantic_router_at_freeze=sha("src/insurance_eval/semantic_router.py"),
            routing_train_at_freeze=sha("cases/routing_train_v2/train.json"),
            guard_at_freeze=sha("src/insurance_eval/escalation_guard.py"),
        ),
        note="Fresh blind confirmation set. Synthetic author labels; not human or expert judgments. Frozen before any prediction.",
    )
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("n", "dropped", "strict_human", "non_human", "expected", "human_categories")}))
    return manifest


if __name__ == "__main__":
    build()
