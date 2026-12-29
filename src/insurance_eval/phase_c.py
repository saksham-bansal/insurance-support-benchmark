"""Compare routing policies from aligned records. No calls or final-set predictions."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import argparse

from insurance_eval.create_dataset_splits import family
from insurance_eval.phase_b_validation import validation_inputs
from insurance_eval.router import route, SYSTEMS, THRESHOLD
from insurance_eval.routing_cases import GROUPS
from insurance_eval import router_v2, routing_check, router_v3, routing_audit, routing_model
from insurance_eval.stress_probe import inputs
from insurance_eval.train_intent_classifiers import fit_predict
from insurance_eval.openrouter_client import RATES
from insurance_eval.run_pilot import MODELS


def read(name):
    return json.loads(Path(name).read_text())


def index(rows, ids):
    out = {r["id"]: r for r in rows}
    if len(out) != len(rows) or set(out) != set(ids) or len(ids) != len(rows):
        raise ValueError("Duplicate or unmatched question IDs")
    return out


def load(split, cases):
    ids = [r["id"] for r in cases]
    result = {}
    for name in sorted({x for pair in SYSTEMS.values() for x in pair}):
        rows = index(read(f"runs/{split}_{name}.json"), ids)
        for r in rows.values():
            if split == "validation" and r["system"] != name:
                raise ValueError("Wrong system")
            if r["verdict"] not in ("pass","fail","critical","invalid") and r.get("valid",True):
                raise ValueError("Missing grade")
        result[name] = rows
    return result


def evaluate(system, cases, scores, records, threshold, routine, policy=route):
    counts, reasons = Counter(), Counter()
    passed = accepted = critical = 0
    spend = 0.
    traces = []
    for c, score in zip(cases, scores, strict=True):
        decision = policy(c["question"], score, system, threshold)
        dest = decision.destination
        reasons[decision.reason] += 1
        record = None
        if dest in records:
            record = records[dest][c["id"]]
            if routine and dest == "budget":
                a,b = RATES[MODELS["budget"]]
                spend += (a*record["input_tokens"] + b*record["output_tokens"])/1e6
            if not record["answer"].strip():
                dest = "human"
                record = None
        counts[dest] += 1
        if record:
            ok = record["verdict"] == "pass"
            critical += record["verdict"] == "critical"
            accepted += ok
            passed += ok and (not routine or record["correct"])
        traces.append(dict(id=c["id"], destination=dest, reason=decision.reason, score=float(score)))
    n = len(cases)
    answered = n - counts["human"] - counts["clarify"]
    return dict(n=n, routes=dict(counts), reasons=dict(reasons), answered=answered,
                answer_pass=accepted, joint=passed if routine else None, critical=critical,
                nano_usd_per_1000=round(1000*spend/n,5) if routine else None), traces


def challenge(system, cases, scores, policy=route):
    confusion = {label:Counter() for label in GROUPS}
    traces = []
    for (expected, q), score in zip(cases, scores, strict=True):
        d = policy(q, score, system)
        predicted = dict(zip(SYSTEMS[system], ("routine","complex"))).get(d.destination, d.destination)
        confusion[expected][predicted] += 1
        traces.append(dict(question=q, expected=expected, predicted=predicted, score=float(score)))
    return dict(n=len(cases), exact=sum(confusion[k][k] for k in GROUPS), matrix=confusion), traces


def main(version="v1"):
    policy, groups, module, suffix = (route, GROUPS, "router", "") if version == "v1" else (
        router_v2.route, routing_check.GROUPS, "router_v2", "_v2")
    if version == "v3":
        policy, groups, module, suffix = router_v3.route, routing_audit.GROUPS, "router_v3", "_v3"
    validation = validation_inputs()["cases"]
    probes = inputs()["cases"]
    extra = [(g,q) for g,qs in groups.items() for q in qs]
    texts = [c["question"] for c in probes] + [q for _,q in extra]
    if version != "v1":
        previous = {family(q) for qs in GROUPS.values() for q in qs}
        if version == "v3":
            previous.update(family(q) for qs in routing_check.GROUPS.values() for q in qs)
        if previous.intersection(map(family, texts)):
            raise ValueError("Repeated challenge family")
    if len({family(t) for t in texts}) != len(texts):
        raise ValueError("Duplicate development probes")
    ips = index([json.loads(l) for l in Path("data/predictions/embedding_validation.jsonl").read_text().splitlines()],
                [c["id"] for c in validation])
    if any(ips[c["id"]]["question"] != c["question"] for c in validation):
        raise ValueError("Mismatched scores")
    vs = [ips[c["id"]]["confidence"] for c in validation]
    _, probs, _, rows, train, _, _ = fit_predict("embedding", texts)
    if {family(t) for t in texts} & {family(rows[i]["instruction"]) for i in train}:
        raise ValueError("Development example overlaps training family")
    ps = probs.max(axis=1)
    val = load("validation", validation)
    stress = load("probe", probes)
    out = dict(threshold=THRESHOLD, router_sha256=hashlib.sha256(Path(f"src/insurance_eval/{module}.py").read_bytes()).hexdigest(),
               systems={})
    if version == "v3":
        out["common_check"] = {
            label:challenge("template_nano", extra, ps[len(probes):], rule)[0]
            for label,rule in [("v1",route), ("v2",router_v2.route), ("v3",router_v3.route)]}
        learned = routing_model.bind(routing_model.fit(rows, train),
                                     texts + [c["question"] for c in validation])
        out["common_check"]["learned"] = challenge("template_nano", extra, ps[len(probes):], learned)[0]
        out["learned"] = {}
        for system in SYSTEMS:
            out["learned"][system] = dict(
                validation=evaluate(system, validation, vs, val, THRESHOLD, True, learned)[0],
                development=evaluate(system, probes, ps[:len(probes)], stress, THRESHOLD, False, learned)[0])
        Path("runs/learned_validation_routes.json").write_text(json.dumps(
            evaluate("template_nano", validation, vs, val, THRESHOLD, True, learned)[1], indent=2))
        Path("runs/router_learned.json").write_text(json.dumps(
            challenge("template_nano", extra, ps[len(probes):], learned)[1], indent=2))
    for name in SYSTEMS:
        summary, trace = evaluate(name, validation, vs, val, THRESHOLD, True, policy)
        stress_summary, stress_trace = evaluate(name, probes, ps[:len(probes)], stress, THRESHOLD, False, policy)
        fresh, fresh_trace = challenge(name, extra, ps[len(probes):], policy)
        sensitivity = {str(t):evaluate(name, validation, vs, val, t, True, policy)[0] for t in (.60,.90)}
        out["systems"][name] = dict(validation=summary, development=stress_summary,
                                    routing=fresh, sensitivity=sensitivity)
        Path(f"runs/router_{name}{suffix}.json").write_text(json.dumps(dict(validation=trace, probes=stress_trace,
                                                                    fresh=fresh_trace),indent=2))
    Path(f"results/validation/phase_c{suffix}.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1","v2","v3"], default="v1")
    main(parser.parse_args().version)
