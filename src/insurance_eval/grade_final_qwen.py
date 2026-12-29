"""Score both frozen Qwen finalists without changing the earlier four-system record."""
import argparse
import json
from pathlib import Path
from random import Random

from insurance_eval.final_qwen import inputs
from insurance_eval.phase_b import digest
from insurance_eval.run_final_test import (
    GPT_JUDGE, QWEN_JUDGE, checks, grade_rows, ledger_stats, parse,
    stratified_bootstrap_diff, summarize_system, verify_and_load,
)

ARMS = ("base", "tuned")


def verify(raw, data):
    ids = {c["id"] for c in data["cases"]}
    if len(ids) != 780 or raw.get("inputs") != digest(data) or raw.get("adapter") != data["adapter"]:
        raise ValueError("Wrong input digest, count or checkpoint")
    for name in ARMS:
        records = raw.get(name, {})
        if set(records) != ids:
            raise ValueError(f"Unpaired {name} IDs")
        for item in records.values():
            if not isinstance(item.get("text"), str) or item.get("finish") not in ("stop", "length"):
                raise ValueError("Invalid generation record")


def row(name, c, rec):
    obj = parse(rec, ["intent", "answer"])
    answer = obj.get("answer", "")
    label = obj.get("intent", "invalid")
    return dict(id=c["id"], suite=c["suite"], kind=c["kind"], system=name,
                intent=label, correct=label == c["gold"] if c["kind"] == "routine" else None,
                answer=answer, valid=bool(answer), finish=rec["finish"],
                **checks(answer, c.get("reference", "")))


def compare(a, b, cases):
    selected = [i for i, c in enumerate(cases) if c["suite"] == "primary_bitext_test"]
    strata = [cases[i]["gold"] for i in selected]
    result = {}
    for judge in ("gpt", "qwen"):
        for joint in (False, True):
            def flags(rows):
                return [rows[i][judge+"_verdict"] == "pass" and
                        (not joint or bool(rows[i]["correct"])) for i in selected]
            x, y = flags(a), flags(b)
            result[judge + ("_joint" if joint else "_answer")] = dict(
                **stratified_bootstrap_diff(x, y, strata),
                wins=sum(i and not j for i, j in zip(x, y, strict=True)),
                losses=sum(j and not i for i, j in zip(x, y, strict=True)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    raw = json.loads(Path("runs/final-qwen-39.json").read_text())
    verify(raw, inputs())
    _, _, _, cases = verify_and_load()
    by_id = {c["id"]: c for c in cases}
    frontier = json.loads(Path("runs/final_frontier_graded.json").read_text())
    if [r["id"] for r in frontier] != list(by_id):
        raise ValueError("Frontier order mismatch")
    original = json.loads(Path("results/final_test/summary.json").read_text())
    if summarize_system("frontier", frontier, by_id) != original["systems"]["frontier"]:
        raise ValueError("Frontier score mismatch")
    systems = {name: [row(name, c, raw[name][c["id"]]) for c in cases] for name in ARMS}
    print("Verified 780 pairs. Ledger", ledger_stats(), flush=True)
    if args.verify_only:
        return
    mixed = systems["base"] + systems["tuned"]
    Random(117).shuffle(mixed)
    for key, judge in (("gpt", GPT_JUDGE), ("qwen", QWEN_JUDGE)):
        for start in range(0, len(mixed), 80):
            batch = mixed[start:start+80]
            grades = grade_rows(batch, by_id, judge, args.live, 18.0, workers=6)
            for r, (v, reason) in zip(batch, grades, strict=True):
                r[key+"_verdict"], r[key+"_reason"] = v, reason
            print(key, start+len(batch), ledger_stats(), flush=True)
    for name, rows in systems.items():
        Path(f"runs/final_{name}_graded.json").write_text(json.dumps(rows, indent=1))
    report = dict(inputs=raw["inputs"], adapter=raw["adapter"],
                  judges=dict(primary=GPT_JUDGE, sensitivity=QWEN_JUDGE),
                  systems={k: summarize_system(k, v, by_id) for k, v in systems.items()},
                  primary_vs_frontier={k: compare(v, frontier, cases) for k, v in systems.items()},
                  tuned_vs_base=compare(systems["tuned"], systems["base"], cases))
    Path("results/final_test/qwen.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
