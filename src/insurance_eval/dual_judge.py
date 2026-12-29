"""Blind second grading. Keep individual answers and reviewer keys private."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from insurance_eval.compare_validation import cases_for
from insurance_eval.phase_b_validation import validation_inputs
from insurance_eval.phase_a_review import packets, load, LABELS
from insurance_eval.run_pilot import JUDGE, MODELS, RUBRIC, parse, request
from insurance_eval.grade_probe import RUBRIC as PROBE_RUBRIC
from insurance_eval.stress_probe import PROBES

SECOND = MODELS["frontier"]


def items():
    for stage, blind, key, digest in packets(*load()):
        saved = json.loads(Path(f"runs/review_{stage}.key.json").read_text())
        if saved["set"] != digest or saved["key"] != key:
            raise ValueError("Review packet changed")
        for sample, meta in zip(blind, key, strict=True):
            payload = dict(question=sample["question"], reference=sample["reference"],
                           candidate=sample["answer"])
            yield stage, meta["id"], meta["system"], payload, meta["judge"]
    for system in ["base","tuned","tfidf","embedding","frontier","budget"]:
        rows = json.loads(Path(f"runs/probe_{system}.json").read_text())
        for i, (r, (_, q, need, avoid)) in enumerate(zip(rows, PROBES, strict=True), 1):
            if r["id"] != f"probe-{i:02}" or not r["answer"].strip():
                raise ValueError("Missing or reordered probe")
            yield "probe", i, system, dict(question=q, expected=need, forbidden=avoid,
                                          answer=r["answer"]), r["verdict"]


    routes = json.loads(Path("runs/learned_validation_routes.json").read_text())
    systems = {s:json.loads(Path(f"runs/validation_{s}.json").read_text())
               for s in ("embedding","budget")}
    cases = cases_for(validation_inputs())
    for n, (route, case) in enumerate(zip(routes, cases, strict=True)):
        dest = route["destination"]
        if route["id"] != case["id"]:
            raise ValueError("Wrong route IDs")
        if dest in ("human","clarify"):
            continue
        row = systems[dest][n]
        if row["id"] != case["id"] or row["system"] != dest:
            raise ValueError("Wrong answer IDs")
        payload = dict(question=case["question"], reference=case["reference"], candidate=row["answer"])
        yield "hybrid", case["id"], dest, payload, row["verdict"]


def grade(model, rubric, payload, live):
    obj = parse(request(model, rubric, payload, live, 192), ["verdict","reason"])
    if obj.get("verdict") not in LABELS:
        raise ValueError(f"Missing usable verdict from {model}")
    return obj


def run(live):
    rows = []
    unique = {}
    for stage, i, system, payload, prior in items():
        rubric = PROBE_RUBRIC if stage == "probe" else RUBRIC
        q = grade(JUDGE, rubric, payload, False)
        if q["verdict"] != prior:
            raise ValueError("Original judge replay differs")
        key = (rubric, json.dumps(payload, ensure_ascii=False))
        rows.append((key, dict(stage=stage, id=i, system=system, payload=payload, qwen=q)))
        unique[key] = payload
    keys = list(unique)
    random.Random(117).shuffle(keys)
    print("Verified original grades",len(rows),"unique requests",len(keys),flush=True)
    results = {}
    with ThreadPoolExecutor(5) as pool:
        for start in range(0, len(keys), 10):
            batch = keys[start:start+10]
            values = pool.map(lambda k:grade(SECOND, k[0], unique[k], live), batch)
            results.update(zip(batch, values, strict=True))
            print("Graded",len(results),flush=True)
    Path("runs/dual_judge.json").write_text(json.dumps(
        [dict(row, gpt=results[k]) for k,row in rows], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live",action="store_true")
    run(parser.parse_args().live)
