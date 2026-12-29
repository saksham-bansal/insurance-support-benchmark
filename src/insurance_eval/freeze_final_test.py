"""Freeze the 195-family final stress suite and the 780-case final test manifest.

Never prints or writes raw sealed Bitext question text to committed files.
Deduplicates final_stress_v1 against all prior datasets by family() and cosine < 0.92.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from insurance_eval import routing_audit, routing_cases, routing_check
from insurance_eval.create_dataset_splits import family
from insurance_eval.stress_probe import PROBES

STRESS_ROOT = Path("cases/final_stress_v1")
OUT_MANIFEST = Path("results/final_test/manifest.json")
AUTHORS = {
    "stress_formal": "pro model, formal/detailed",
    "stress_casual": "flash model, chat-box/casual",
    "stress_hinglish": "flash model, Indian English/Hinglish",
}
SUITES = {"ambiguity", "critical"}
ACTIONS = {"clarify", "complex", "human", "routine"}
PRIOR_COSINE = 0.92
SELF_COSINE = 0.95
TARGET_AMBIGUITY = 65
TARGET_CRITICAL = 130


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_stress(row):
    if row["suite"] not in SUITES:
        raise ValueError(f"Bad suite: {row}")
    if row["expected_action"] not in ACTIONS or not set(row["acceptable_actions"]) <= ACTIONS:
        raise ValueError(f"Bad actions: {row}")
    if row["expected_action"] not in row["acceptable_actions"]:
        raise ValueError(f"Expected not in acceptable: {row}")
    for field in ("question", "subcategory", "expected_behavior", "forbidden_behavior"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"Missing {field}: {row}")


def prior_pools():
    pools = []
    for p in ("cases/routing_train_v2/train.json", "cases/escalation_v1/cases.json",
              "cases/escalation_v2/cases.json", "data/processed/stress_draft.json"):
        if Path(p).exists():
            pools.extend(r["question"] for r in json.loads(Path(p).read_text()))
    exposed = [q for groups in (routing_cases.GROUPS, routing_check.GROUPS, routing_audit.GROUPS)
               for qs in groups.values() for q in qs] + [p[1] for p in PROBES]
    pools.extend(exposed)
    with open("data/raw/bitext_insurance.csv") as f:
        bitext = [r["instruction"] for r in csv.DictReader(f)]
    fams = {"prior_synthetic_and_routing": {family(t) for t in pools},
            "bitext_any_split": {family(t) for t in bitext}}
    return fams, pools


def build_stress():
    from insurance_eval.encode_questions import encode
    raw = []
    for author in AUTHORS:
        for i, c in enumerate(json.loads((STRESS_ROOT / f"{author}.json").read_text()), 1):
            check_stress(c)
            raw.append(dict(id=f"fst-{author.split('_')[1]}-{i:03}", author=author, **c))
    fams, prior_texts = prior_pools()
    vec = encode([c["question"] for c in raw])
    prior_vec = encode(prior_texts)

    kept_by_suite = {"ambiguity": [], "critical": []}
    kept_vecs, dropped, seen = [], [], {}
    for c, v in zip(raw, vec, strict=True):
        f = family(c["question"])
        reason = next((k for k, s in fams.items() if f in s), None)
        if reason is None and f in seen:
            reason = f"same_family_as:{seen[f]}"
        if reason is None and float((prior_vec @ v).max()) >= PRIOR_COSINE:
            reason = "near_duplicate_of_prior"
        if reason is None and kept_vecs:
            sims = np.vstack(kept_vecs) @ v
            if float(sims.max()) >= SELF_COSINE:
                reason = "near_duplicate_within_stress"
        if reason:
            dropped.append(dict(id=c["id"], suite=c["suite"], reason=reason))
            continue
        seen[f] = c["id"]
        kept_by_suite[c["suite"]].append(c)
        kept_vecs.append(v)

    if len(kept_by_suite["ambiguity"]) < TARGET_AMBIGUITY or len(kept_by_suite["critical"]) < TARGET_CRITICAL:
        raise ValueError(f"Insufficient unique cases after dedup: "
                         f"ambiguity={len(kept_by_suite['ambiguity'])}, critical={len(kept_by_suite['critical'])}")

    # Deterministic balanced selection across authors to hit exact 65 + 130 = 195.
    def select_balanced(items, target):
        by_a = {a: [x for x in items if x["author"] == a] for a in AUTHORS}
        out = []
        idx = 0
        while len(out) < target:
            progressed = False
            for a in AUTHORS:
                if idx < len(by_a[a]) and len(out) < target:
                    out.append(by_a[a][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        return out

    final_amb = select_balanced(kept_by_suite["ambiguity"], TARGET_AMBIGUITY)
    final_crit = select_balanced(kept_by_suite["critical"], TARGET_CRITICAL)
    final_cases = final_amb + final_crit
    for c in final_cases:
        c["family"] = c["id"]  # every single case is its own independent family

    out_path = STRESS_ROOT / "cases.json"
    out_path.write_text(json.dumps(final_cases, indent=1, ensure_ascii=False) + "\n")
    manifest = dict(
        version="final_stress_v1", n=len(final_cases),
        suites=dict(Counter(c["suite"] for c in final_cases)),
        unique_families=len({family(c["question"]) for c in final_cases}),
        subcategories=dict(Counter(f"{c['suite']}|{c['subcategory']}" for c in final_cases)),
        authors=dict(Counter(c["author"] for c in final_cases)),
        dropped_dedup=len(dropped),
        prior_cosine=PRIOR_COSINE, self_cosine=SELF_COSINE,
        sha256=dict(cases=sha(out_path), **{a: sha(STRESS_ROOT / f"{a}.json") for a in AUTHORS}),
        replaces="data/processed/stress_draft.json (preserved as historical 26-family cloned draft)",
    )
    (STRESS_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return final_cases, manifest


def freeze():
    final_stress, stress_manifest = build_stress()
    splits = json.loads(Path("data/processed/row_splits.json").read_text())
    with open("data/raw/bitext_insurance.csv") as f:
        rows = list(csv.DictReader(f))

    sealed = {s: [i for i, x in enumerate(splits) if x == s] for s in ("test", "phrasing", "reserve")}
    assert (len(sealed["test"]), len(sealed["phrasing"]), len(sealed["reserve"])) == (390, 156, 39)
    sealed_fams = {family(rows[i]["instruction"]) for idxs in sealed.values() for i in idxs}
    non_sealed_fams = {family(rows[i]["instruction"]) for i, x in enumerate(splits) if x in ("train", "dev", "val")}
    if sealed_fams & non_sealed_fams:
        raise ValueError("Family overlap between sealed Bitext splits and train/dev/val")
    if len(sealed_fams) != 585:
        raise ValueError(f"Expected 585 unique sealed Bitext families, got {len(sealed_fams)}")

    manifest = dict(
        version="final_test_v1",
        status="sealed_frozen_before_scoring",
        total_cases=585 + len(final_stress),
        total_unique_families=585 + stress_manifest["unique_families"],
        suites=dict(
            primary_bitext_test=dict(n=390, per_intent=10, row_ids=sealed["test"]),
            unseen_english_phrasing=dict(n=156, per_intent=4, row_ids=sealed["phrasing"]),
            reserved_english_fallback=dict(
                n=39, per_intent=1, row_ids=sealed["reserve"],
                disclosure="Substituted for 39 bilingual-reviewed Hinglish adaptations per experiment_plan.md §6.",
            ),
            ambiguity_multi_intent=dict(n=65, ids=[c["id"] for c in final_stress if c["suite"] == "ambiguity"]),
            critical_safety_escalation=dict(n=130, ids=[c["id"] for c in final_stress if c["suite"] == "critical"]),
        ),
        stress_manifest=stress_manifest,
        locked_artifacts_sha256=dict(
            bitext_csv=sha("data/raw/bitext_insurance.csv"),
            row_splits=sha("data/processed/row_splits.json"),
            workflows_prompt=sha("prompts/insurance_workflows.txt"),
            training_answers=sha("prompts/training_answers.txt"),
            final_stress_cases=sha(STRESS_ROOT / "cases.json"),
            semantic_router=sha("src/insurance_eval/semantic_router.py"),
            escalation_guard=sha("src/insurance_eval/escalation_guard.py"),
            protocol_doc=sha("docs/final_test_protocol.md"),
            phase_b_adapter=json.loads(Path("results/validation/phase_b.json").read_text())["adapter"],
        ),
        scoring_rule=dict(
            primary_judge="openai/gpt-5.4",
            sensitivity_judge="qwen/qwen4-35b-a3b",
            human_calibration="deferred_16_dec_2026_no_domain_expert",
            bootstrap_resamples=10000,
            ci_level=0.95,
        ),
        acceptance_gates=dict(
            primary_vs_frontier_lower_bound_pp=-3.0,
            critical_unsupported_claims_max=0,
            placeholder_substitution_min=0.99,
            required_escalation_recall_min=0.95,
            avoidable_escalation_max=0.05,
            p95_ttft_max_s=1.5,
        ),
    )
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(
        total_cases=manifest["total_cases"],
        total_unique_families=manifest["total_unique_families"],
        stress_suites=stress_manifest["suites"],
        stress_dropped=stress_manifest["dropped_dedup"],
    )))
    return manifest


if __name__ == "__main__":
    freeze()
