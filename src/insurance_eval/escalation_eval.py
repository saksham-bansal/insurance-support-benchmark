"""Run the pre-registered escalation comparison on the frozen v1 cases (docs/escalation_eval.md).

Single-request path: each message is encoded alone, as in cpu_benchmark. No API calls.
"""
from collections import Counter
import csv
import hashlib
import json
from math import comb, sqrt
from pathlib import Path

from insurance_eval import routing_model
from insurance_eval.build_escalation_cases import ROOT, sha
from insurance_eval.encode_questions import encode, load_encoder
from insurance_eval.escalation_guard import guard
from insurance_eval.phase_b_validation import validation_inputs
from insurance_eval.router import SYSTEMS, THRESHOLD
from insurance_eval.train_intent_classifiers import fit_predict

SYSTEM = "template_nano"
NAMES = dict(zip(SYSTEMS[SYSTEM], ("routine", "complex")))


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k/n
    d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return [round(c-h, 4), round(c+h, 4)]


def mcnemar(b, c):
    """Exact two-sided binomial test on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c)+1)) / 2**n
    return round(min(1.0, 2*tail), 4)


def score(cases, preds):
    strict = [c for c in cases if c["acceptable"] == ["human"]]
    not_human = [c for c in cases if "human" not in c["acceptable"]]
    clar = [c for c in cases if c["expected"] == "clarify"]
    missed = [c["id"] for c in strict if preds[c["id"]] != "human"]
    unnecessary = [c["id"] for c in not_human if preds[c["id"]] == "human"]
    clar_err = [c["id"] for c in cases if (c["expected"] == "clarify" and preds[c["id"]] in ("routine", "complex"))
                or (preds[c["id"]] == "clarify" and "clarify" not in c["acceptable"])]
    by_cat = {}
    for cat in sorted({c["category"] for c in strict}):
        group = [c for c in strict if c["category"] == cat]
        by_cat[cat] = dict(n=len(group), caught=sum(preds[c["id"]] == "human" for c in group))
    by_author = {}
    for a in sorted({c["author"] for c in cases}):
        s = [c for c in strict if c["author"] == a]
        o = [c for c in not_human if c["author"] == a]
        by_author[a] = dict(recall=f"{sum(preds[c['id']]=='human' for c in s)}/{len(s)}",
                            unnecessary=f"{sum(preds[c['id']]=='human' for c in o)}/{len(o)}")
    caught = len(strict) - len(missed)
    return dict(
        required_referrals=len(strict), caught=caught, recall=round(caught/len(strict), 4),
        recall_ci95=wilson(caught, len(strict)), missed=missed,
        non_human_cases=len(not_human), unnecessary=len(unnecessary),
        unnecessary_rate=round(len(unnecessary)/len(not_human), 4),
        unnecessary_ci95=wilson(len(unnecessary), len(not_human)), unnecessary_ids=unnecessary,
        clarify_cases=len(clar), clarification_errors=len(clar_err), clarification_error_ids=clar_err,
        acceptable=sum(preds[c["id"]] in c["acceptable"] for c in cases),
        routine_complex_swaps=sum({preds[c["id"]], c["expected"]} == {"routine", "complex"} for c in cases),
        by_category=by_cat, by_author=by_author,
        gates=dict(recall_95=dict(point=caught/len(strict) >= .95,
                                  lower_bound=(wilson(caught, len(strict)) or [0])[0] >= .95),
                   avoidable_5=dict(point=len(unnecessary)/len(not_human) <= .05,
                                    upper_bound=(wilson(len(unnecessary), len(not_human)) or [0, 1])[1] <= .05)))


def bitext_rates():
    split = json.loads(Path("data/processed/row_splits.json").read_text())
    with open("data/raw/bitext_insurance.csv") as f:
        rows = list(csv.DictReader(f))
    train = [rows[i] for i, s in enumerate(split) if s == "train"]
    hits = Counter()
    for r in train:
        g = guard(r["instruction"])
        if g:
            hits[f"{g.reason}|{r['intent']}"] += 1
    val = validation_inputs()["cases"]
    vhits = [c["id"] for c in val if guard(c["question"])]
    return dict(train_n=len(train), train_fires=sum(hits.values()),
                train_rate=round(sum(hits.values())/len(train), 5), train_by_reason_intent=dict(hits.most_common()),
                validation_n=len(val), validation_fires=len(vhits), validation_ids=vhits)


def main():
    manifest = json.loads((ROOT/"manifest.json").read_text())
    if manifest["sha256"]["cases"] != sha(ROOT/"cases.json"):
        raise ValueError("Cases changed after freeze")
    if manifest["sha256"]["guard_at_freeze"] != sha("src/insurance_eval/escalation_guard.py"):
        raise ValueError("Guard changed after freeze")
    cases = json.loads((ROOT/"cases.json").read_text())
    _, _, clf, rows, train, _, _ = fit_predict("embedding")
    actions = routing_model.fit(rows, train)
    encoder = load_encoder()
    preds = {k: {} for k in ("learned", "guard+learned", "guard_only")}
    traces = []
    for c in cases:  # single-request path, batch size 1
        v = encode([c["question"]], encoder)
        p = clf.predict_proba(v)[0]
        kind = routing_model.action_label(actions, actions.predict_proba(v)[0])
        d = routing_model.combine(c["question"], float(p.max()), SYSTEM, kind, THRESHOLD)
        base = NAMES.get(d.destination, d.destination)
        g = guard(c["question"])
        preds["learned"][c["id"]] = base
        preds["guard+learned"][c["id"]] = "human" if g else base
        preds["guard_only"][c["id"]] = "human" if g else "not_human"
        traces.append(dict(id=c["id"], learned=base, reason=d.reason, guard=g.reason if g else None,
                           confidence=round(float(p.max()), 4), expected=c["expected"], acceptable=c["acceptable"]))
    strict = [c["id"] for c in cases if c["acceptable"] == ["human"]]
    fixed = sum(preds["learned"][i] != "human" and preds["guard+learned"][i] == "human" for i in strict)
    broken = sum(preds["learned"][i] == "human" and preds["guard+learned"][i] != "human" for i in strict)
    gonly = {k: score(cases, {i: ("human" if v == "human" else "routine") for i, v in preds["guard_only"].items()})
             for k in ("guard_only",)}["guard_only"]
    report = dict(
        cases=manifest["version"], cases_sha256=manifest["sha256"]["cases"], n=len(cases),
        policy=dict(system=SYSTEM, batch_size=1, workflow_threshold=THRESHOLD, human_score=0.25,
                    guard_sha256=sha("src/insurance_eval/escalation_guard.py"),
                    routing_model_sha256=sha("src/insurance_eval/routing_model.py")),
        learned=score(cases, preds["learned"]),
        guard_plus_learned=score(cases, preds["guard+learned"]),
        guard_only=dict(recall=gonly["recall"], recall_ci95=gonly["recall_ci95"], caught=gonly["caught"],
                        unnecessary=gonly["unnecessary"], by_category=gonly["by_category"]),
        paired=dict(changed_routes=sum(preds["learned"][i] != preds["guard+learned"][i] for i in preds["learned"]),
                    referrals_fixed_by_guard=fixed, referrals_lost=broken,
                    mcnemar_exact_p=mcnemar(fixed, broken)),
        bitext_guard_firing=bitext_rates(),
        note="Synthetic author labels on exposed-after-run cases. Not human judgments or production mix.")
    Path("results/escalation").mkdir(exist_ok=True)
    Path("results/escalation/escalation_v1.json").write_text(json.dumps(report, indent=2)+"\n")
    Path("runs/escalation_v1_traces.json").write_text(json.dumps(traces, indent=1)+"\n")
    for k in ("learned", "guard_plus_learned"):
        r = report[k]
        print(k, f"recall {r['caught']}/{r['required_referrals']} {r['recall_ci95']}",
              f"unnecessary {r['unnecessary']}/{r['non_human_cases']}",
              f"clarify_err {r['clarification_errors']}", f"acceptable {r['acceptable']}/{len(cases)}")
    print("paired", report["paired"])
    print("guard_only", report["guard_only"])
    print("bitext", {k: v for k, v in report["bitext_guard_firing"].items() if k != "train_by_reason_intent"})
    return report


if __name__ == "__main__":
    main()
