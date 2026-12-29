"""Development evaluation of the semantic two-stage escalation router.

Compares on:
1. 5-fold CV on training data ONLY (used to select hyperparameters).
2. Exposed escalation_v1 (143 cases, development diagnostic ONLY).
3. 200 Bitext validation questions on the pinned single-request (batch=1) path,
   reusing cached Qwen grades and cached GPT-5.4 grades where available, plus CPU timing.
No API calls and no access to sealed test sets.
"""
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from insurance_eval.build_escalation_cases import ROOT as ESC_V1_ROOT, sha
from insurance_eval.build_routing_train import ROOT as TRAIN_ROOT
from insurance_eval.encode_questions import encode, load_encoder
from insurance_eval.escalation_eval import mcnemar, score
from insurance_eval.openrouter_client import RATES
from insurance_eval.phase_b_validation import validation_inputs
from insurance_eval.router import SYSTEMS, THRESHOLD
from insurance_eval.run_pilot import MODELS
from insurance_eval.semantic_router import SemanticRouter, cv_select_human_gate, hard_guard
from insurance_eval.train_intent_classifiers import fit_predict

SYSTEM = "template_nano"
NAMES = dict(zip(SYSTEMS[SYSTEM], ("routine", "complex")))


def eval_cases(router, clf, encoder, cases):
    preds, traces = {}, []
    for c in cases:
        v = encode([c["question"]], encoder)
        p = clf.predict_proba(v)[0]
        d = router.route_vector(c["question"], v[0], float(p.max()), SYSTEM)
        pred = NAMES.get(d.destination, d.destination)
        preds[c["id"]] = pred
        traces.append(dict(id=c["id"], predicted=pred, reason=d.reason,
                           confidence=round(float(p.max()), 4),
                           expected=c["expected"], acceptable=c["acceptable"]))
    return score(cases, preds), preds, traces


def eval_validation(router, clf, encoder):
    data = validation_inputs()
    cases = data["cases"]
    choices = {s: json.loads(Path(f"runs/validation_{s}.json").read_text())
               for s in ("embedding", "budget", "base", "tuned")}
    prev = json.loads(Path("runs/cpu_routes.json").read_text())
    # Warm up single-request path.
    for c in cases[:10]:
        v = encode([c["question"]], encoder)
        p = clf.predict_proba(v)[0]
        router.route_vector(c["question"], v[0], float(p.max()), SYSTEM)

    times, counts, reasons = [], Counter(), Counter()
    joint, accepted, tokens = Counter(), Counter(), Counter()
    changed = 0
    routes = []
    for i, (c, old) in enumerate(zip(cases, prev, strict=True)):
        t0 = perf_counter()
        v = encode([c["question"]], encoder)
        p = clf.predict_proba(v)[0]
        d = router.route_vector(c["question"], v[0], float(p.max()), SYSTEM)
        times.append((perf_counter() - t0) * 1000.0)
        dest = d.destination
        label = clf.classes_[int(p.argmax())]
        assert c["id"] == old["id"] == choices["embedding"][i]["id"]
        changed += int(dest != old["destination"])
        counts[dest] += 1
        reasons[d.reason] += 1
        routes.append(dict(id=c["id"], destination=dest, reason=d.reason, intent=label))
        if dest in choices:
            for scheme, arm in [("template_nano", dest),
                                ("local", "base" if dest == "budget" else dest),
                                ("tuned_nano", "tuned" if dest == "embedding" else dest)]:
                r = choices[arm][i]
                assert r["id"] == c["id"]
                ok = r["verdict"] == "pass"
                accepted[scheme] += int(ok)
                joint[scheme] += int(ok and r["correct"])
            if dest == "budget":
                for field in ("input_tokens", "output_tokens"):
                    tokens[field] += choices["budget"][i][field]

    a, b = RATES[MODELS["budget"]]
    nano_usd_per_1000 = round(1000 * (a * tokens["input_tokens"] + b * tokens["output_tokens"]) / 1e6 / len(cases), 5)
    return dict(
        n=len(cases), batch=1, changed_vs_cpu_learned=changed,
        destinations=dict(counts), reasons=dict(reasons),
        qwen_judge_joint=dict(joint), qwen_judge_accepted=dict(accepted),
        nano_tokens=dict(tokens), nano_usd_per_1000=nano_usd_per_1000,
        p50_p95_ms=[round(x, 3) for x in np.percentile(times, [50, 95]).tolist()],
        requests_s=round(len(times) * 1000.0 / sum(times), 2),
    ), routes


def bitext_hard_guard_rates():
    split = json.loads(Path("data/processed/row_splits.json").read_text())
    with open("data/raw/bitext_insurance.csv") as f:
        rows = list(csv.DictReader(f))
    train = [rows[i] for i, s in enumerate(split) if s == "train"]
    hits = Counter()
    for r in train:
        g = hard_guard(r["instruction"])
        if g:
            hits[g.reason] += 1
    val = validation_inputs()["cases"]
    vhits = [c["id"] for c in val if hard_guard(c["question"])]
    return dict(train_n=len(train), train_fires=sum(hits.values()),
                train_rate=round(sum(hits.values()) / len(train), 5),
                train_by_reason=dict(hits), validation_n=len(val),
                validation_fires=len(vhits), validation_ids=vhits)


def main():
    train_manifest = json.loads((TRAIN_ROOT / "manifest.json").read_text())
    if train_manifest["sha256"]["train"] != sha(TRAIN_ROOT / "train.json"):
        raise ValueError("Training set changed after manifest build")
    esc_manifest = json.loads((ESC_V1_ROOT / "manifest.json").read_text())
    cases = json.loads((ESC_V1_ROOT / "cases.json").read_text())

    _, _, clf, rows, train_idx, _, _ = fit_predict("embedding")
    encoder = load_encoder()

    best_cv, cv_grid = cv_select_human_gate(rows, train_idx, encoder=encoder)
    print("CV best:", best_cv)

    sem_guard = SemanticRouter.fit(rows, train_idx, C_human=best_cv["C"],
                                   human_threshold=best_cv["threshold"],
                                   use_guard=True, encoder=encoder)
    sem_only = SemanticRouter.fit(rows, train_idx, C_human=best_cv["C"],
                                  human_threshold=best_cv["threshold"],
                                  use_guard=False, encoder=encoder)

    res_sg, preds_sg, traces_sg = eval_cases(sem_guard, clf, encoder, cases)
    res_so, preds_so, _ = eval_cases(sem_only, clf, encoder, cases)

    # Compare against saved guard+learned baseline on the exact same escalation_v1 IDs.
    prev_traces = json.loads(Path("runs/escalation_v1_traces.json").read_text())
    prev_gl = {t["id"]: ("human" if t["guard"] else t["learned"]) for t in prev_traces}
    strict = [c["id"] for c in cases if c["acceptable"] == ["human"]]
    not_human = [c["id"] for c in cases if "human" not in c["acceptable"]]

    rec_fixed = sum(prev_gl[i] != "human" and preds_sg[i] == "human" for i in strict)
    rec_lost = sum(prev_gl[i] == "human" and preds_sg[i] != "human" for i in strict)
    fp_fixed = sum(prev_gl[i] == "human" and preds_sg[i] != "human" for i in not_human)
    fp_added = sum(prev_gl[i] != "human" and preds_sg[i] == "human" for i in not_human)

    val_summary, val_routes = eval_validation(sem_guard, clf, encoder)

    report = dict(
        status="exposed_development_comparison_only",
        train_version=train_manifest["version"],
        train_sha256=train_manifest["sha256"]["train"],
        dev_cases=esc_manifest["version"],
        dev_cases_sha256=esc_manifest["sha256"]["cases"],
        cv_selected=best_cv,
        cv_grid=cv_grid,
        semantic_only_v1=res_so,
        hard_guard_plus_semantic_v1=res_sg,
        paired_vs_guard_learned_v1=dict(
            referrals_fixed=rec_fixed, referrals_lost=rec_lost,
            recall_mcnemar_p=mcnemar(rec_fixed, rec_lost),
            unnecessary_fixed=fp_fixed, unnecessary_added=fp_added,
            unnecessary_mcnemar_p=mcnemar(fp_fixed, fp_added),
        ),
        validation_200_single_request=val_summary,
        bitext_hard_guard=bitext_hard_guard_rates(),
        note="escalation_v1 was already exposed; treat v1 metrics as development diagnostics only. Confirm on a fresh blind v2 set.",
    )
    Path("results/escalation").mkdir(exist_ok=True)
    Path("results/escalation/semantic_dev.json").write_text(json.dumps(report, indent=2) + "\n")
    Path("runs/semantic_dev_traces.json").write_text(json.dumps(traces_sg, indent=1) + "\n")
    Path("runs/semantic_val_routes.json").write_text(json.dumps(val_routes, indent=1) + "\n")

    for name, r in [("semantic_only", res_so), ("hard_guard+semantic", res_sg)]:
        print(name, f"recall {r['caught']}/{r['required_referrals']} {r['recall_ci95']}",
              f"unnecessary {r['unnecessary']}/{r['non_human_cases']} {r['unnecessary_ci95']}",
              f"clarify_err {r['clarification_errors']}", f"acceptable {r['acceptable']}/{len(cases)}")
    print("paired vs guard+learned:", report["paired_vs_guard_learned_v1"])
    print("validation 200:", {k: val_summary[k] for k in ("destinations", "qwen_judge_joint", "nano_usd_per_1000", "p50_p95_ms")})
    return report


if __name__ == "__main__":
    main()
