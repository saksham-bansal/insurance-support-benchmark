"""Build and verify the multi-author synthetic routing training set (v2).

Enforces strict separation from escalation_v1, stress_draft, routing_audit, and all
non-train Bitext splits by normalized family and MiniLM cosine similarity.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from insurance_eval import routing_audit
from insurance_eval.create_dataset_splits import family

ROOT = Path("cases/routing_train_v2")
AUTHORS = {
    "train_formal": "pro model, formal/detailed narratives",
    "train_casual": "flash model, chat-box/casual/typos",
    "train_hinglish": "flash model, Indian English/Hinglish/negations",
}
LABELS = {"human", "routine", "complex", "clarify"}
CATEGORIES = {"identity_misuse", "coverage_decision", "contract_change", "account_status", "sensitive_data"}
HOLD_COSINE = 0.92  # strict exclusion against exposed dev and stress draft
SELF_COSINE = 0.95


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(row):
    if row["label"] not in LABELS:
        raise ValueError(f"Bad label: {row}")
    if (row["label"] == "human") != (row.get("category") in CATEGORIES):
        raise ValueError(f"Category mismatch: {row}")


def blocked_sets():
    esc_v1 = [c["question"] for c in json.loads(Path("cases/escalation_v1/cases.json").read_text())]
    stress = [r["question"] for r in json.loads(Path("data/processed/stress_draft.json").read_text())]
    audit = [q for qs in routing_audit.GROUPS.values() for q in qs]
    splits = json.loads(Path("data/processed/row_splits.json").read_text())
    with open("data/raw/bitext_insurance.csv") as f:
        bitext_hold = [r["instruction"] for r, s in zip(csv.DictReader(f), splits, strict=True) if s != "train"]
    fams = {
        "escalation_v1": {family(t) for t in esc_v1},
        "stress_draft": {family(t) for t in stress},
        "routing_audit": {family(t) for t in audit},
        "bitext_non_train": {family(t) for t in bitext_hold},
    }
    return fams, esc_v1 + stress + audit


def build():
    from insurance_eval.encode_questions import encode
    raw = []
    for author in AUTHORS:
        for i, r in enumerate(json.loads((ROOT / f"{author}.json").read_text()), 1):
            check(r)
            raw.append(dict(id=f"tr2-{author.split('_')[1]}-{i:03}", author=author, **r))
    fams, hold_texts = blocked_sets()
    vec = encode([r["question"] for r in raw])
    hold_vec = encode(hold_texts)
    kept, kept_vecs, dropped, seen = [], [], [], {}
    for r, v in zip(raw, vec, strict=True):
        f = family(r["question"])
        reason = next((k for k, s in fams.items() if f in s), None)
        if reason is None and f in seen:
            reason = f"same_family_as:{seen[f]}"
        if reason is None and float((hold_vec @ v).max()) >= HOLD_COSINE:
            reason = "near_duplicate_of_eval_or_stress"
        if reason is None and kept_vecs:
            sims = np.vstack(kept_vecs) @ v
            if float(sims.max()) >= SELF_COSINE:
                reason = f"near_duplicate_of:{kept[int(sims.argmax())]['id']}"
        if reason:
            dropped.append(dict(id=r["id"], reason=reason))
            continue
        seen[f] = r["id"]
        kept.append(r)
        kept_vecs.append(v)
    out = ROOT / "train.json"
    out.write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
    counts = lambda key: {k: sum(r[key] == k for r in kept) for k in sorted({r[key] for r in kept if r[key]})}
    manifest = dict(
        version="routing_train_v2", n=len(kept), dropped=len(dropped), dropped_details=dropped,
        hold_cosine=HOLD_COSINE, self_cosine=SELF_COSINE, authors=AUTHORS,
        labels=counts("label"), human_categories=counts("category"),
        sha256=dict(train=sha(out), spec=sha("docs/escalation_spec.md"),
                    **{a: sha(ROOT / f"{a}.json") for a in AUTHORS}),
        note="Synthetic training data only. Strictly excluded from escalation_v1, stress_draft, routing_audit, and non-train Bitext.",
    )
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(n=len(kept), dropped=len(dropped), labels=manifest["labels"],
                          human_categories=manifest["human_categories"])))
    return manifest


if __name__ == "__main__":
    build()
