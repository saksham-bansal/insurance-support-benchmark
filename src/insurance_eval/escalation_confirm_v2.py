"""Run the pre-registered blind confirmation check on escalation_v2 (docs/escalation_confirm_v2.md).

Refuses to run if cases, semantic_router.py, routing_train_v2/train.json, or
escalation_guard.py differ from the frozen digests in cases/escalation_v2/manifest.json.
No API calls. Single-request (batch=1) path pinned.
"""
import json
from pathlib import Path

from insurance_eval import routing_model
from insurance_eval.build_escalation_cases import sha
from insurance_eval.build_escalation_v2 import ROOT
from insurance_eval.encode_questions import encode, load_encoder
from insurance_eval.escalation_eval import mcnemar, score
from insurance_eval.escalation_guard import guard as legacy_guard
from insurance_eval.router import SYSTEMS, THRESHOLD
from insurance_eval.semantic_router import SemanticRouter
from insurance_eval.train_intent_classifiers import fit_predict

SYSTEM = "template_nano"
NAMES = dict(zip(SYSTEMS[SYSTEM], ("routine", "complex")))
# Frozen hyperparameters from 5-fold training CV during development.
FROZEN_C_HUMAN = 10.0
FROZEN_HUMAN_THRESHOLD = 0.45


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    expected_digests = {
        "cases": ROOT / "cases.json",
        "spec": Path("docs/escalation_spec.md"),
        "semantic_router_at_freeze": Path("src/insurance_eval/semantic_router.py"),
        "routing_train_at_freeze": Path("cases/routing_train_v2/train.json"),
        "guard_at_freeze": Path("src/insurance_eval/escalation_guard.py"),
    }
    for k, path in expected_digests.items():
        if manifest["sha256"][k] != sha(path):
            raise ValueError(f"Digest mismatch for {k}: {path} changed after freeze")

    cases = json.loads((ROOT / "cases.json").read_text())
    _, _, clf, rows, train_idx, _, _ = fit_predict("embedding")
    encoder = load_encoder()

    legacy_actions = routing_model.fit(rows, train_idx)
    sem_router = SemanticRouter.fit(
        rows, train_idx,
        C_human=FROZEN_C_HUMAN,
        human_threshold=FROZEN_HUMAN_THRESHOLD,
        workflow_threshold=THRESHOLD,
        use_guard=True,
        encoder=encoder,
    )

    preds = {"guard+learned": {}, "hard_guard+semantic": {}}
    traces = []
    for c in cases:
        v = encode([c["question"]], encoder)
        p = clf.predict_proba(v)[0]
        conf = float(p.max())

        # Baseline: guard + Phase C learned router (batch=1)
        kind = routing_model.action_label(legacy_actions, legacy_actions.predict_proba(v)[0])
        d_old = routing_model.combine(c["question"], conf, SYSTEM, kind, THRESHOLD)
        g_old = legacy_guard(c["question"])
        p_old = "human" if g_old else NAMES.get(d_old.destination, d_old.destination)

        # Candidate: frozen two-stage semantic router (batch=1)
        d_new = sem_router.route_vector(c["question"], v[0], conf, SYSTEM)
        p_new = NAMES.get(d_new.destination, d_new.destination)

        preds["guard+learned"][c["id"]] = p_old
        preds["hard_guard+semantic"][c["id"]] = p_new
        traces.append(dict(
            id=c["id"], author=c["author"], expected=c["expected"],
            acceptable=c["acceptable"], category=c["category"],
            guard_learned=p_old, semantic=p_new, semantic_reason=d_new.reason,
        ))

    res_old = score(cases, preds["guard+learned"])
    res_new = score(cases, preds["hard_guard+semantic"])

    strict = [c["id"] for c in cases if c["acceptable"] == ["human"]]
    not_human = [c["id"] for c in cases if "human" not in c["acceptable"]]
    rec_fixed = sum(preds["guard+learned"][i] != "human" and preds["hard_guard+semantic"][i] == "human" for i in strict)
    rec_lost = sum(preds["guard+learned"][i] == "human" and preds["hard_guard+semantic"][i] != "human" for i in strict)
    fp_fixed = sum(preds["guard+learned"][i] == "human" and preds["hard_guard+semantic"][i] != "human" for i in not_human)
    fp_added = sum(preds["guard+learned"][i] != "human" and preds["hard_guard+semantic"][i] == "human" for i in not_human)

    report = dict(
        cases=manifest["version"],
        cases_sha256=manifest["sha256"]["cases"],
        n=len(cases),
        policy=dict(
            system=SYSTEM, batch_size=1, workflow_threshold=THRESHOLD,
            C_human=FROZEN_C_HUMAN, human_threshold=FROZEN_HUMAN_THRESHOLD,
            semantic_router_sha256=manifest["sha256"]["semantic_router_at_freeze"],
            routing_train_sha256=manifest["sha256"]["routing_train_at_freeze"],
        ),
        guard_plus_learned=res_old,
        hard_guard_plus_semantic=res_new,
        paired=dict(
            referrals_fixed=rec_fixed, referrals_lost=rec_lost,
            recall_mcnemar_p=mcnemar(rec_fixed, rec_lost),
            unnecessary_fixed=fp_fixed, unnecessary_added=fp_added,
            unnecessary_mcnemar_p=mcnemar(fp_fixed, fp_added),
        ),
        note="Fresh blind confirmation set (escalation_v2). Synthetic author labels; not human judgments or production mix.",
    )
    Path("results/escalation").mkdir(exist_ok=True)
    Path("results/escalation/escalation_v2.json").write_text(json.dumps(report, indent=2) + "\n")
    Path("runs/escalation_v2_traces.json").write_text(json.dumps(traces, indent=1) + "\n")

    for name, r in [("guard+learned", res_old), ("hard_guard+semantic", res_new)]:
        print(name, f"recall {r['caught']}/{r['required_referrals']} ({r['recall']*100:.1f}%) {r['recall_ci95']}",
              f"unnecessary {r['unnecessary']}/{r['non_human_cases']} ({r['unnecessary_rate']*100:.1f}%) {r['unnecessary_ci95']}",
              f"clarify_err {r['clarification_errors']}", f"acceptable {r['acceptable']}/{len(cases)}")
    print("paired:", report["paired"])
    return report


if __name__ == "__main__":
    main()
