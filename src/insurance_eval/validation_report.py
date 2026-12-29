"""Aggregate complete validation runs with a paired within-intent bootstrap."""
import argparse
import json
from pathlib import Path

import numpy as np

from insurance_eval.compare_validation import cases_for, GEMINI, SYSTEMS
from insurance_eval.create_dataset_splits import family
from insurance_eval.grade_phase_b import paired, validate
from insurance_eval.openrouter_client import RATES
from insurance_eval.phase_b_validation import validation_inputs
from insurance_eval.run_pilot import MODELS, JUDGE, summarize


def success(row):
    return int(row["correct"] and row["verdict"] == "pass")


def interval(left, right, gold):
    diff = np.array([success(l) - success(r) for l,r in zip(left, right, strict=True)])
    rng = np.random.default_rng(117)
    totals = np.zeros(20000)
    for label in sorted(set(gold)):
        values = diff[np.array(gold) == label]
        totals += rng.choice(values, (len(totals), len(values))).sum(axis=1)
    return np.percentile(totals * (100 / len(diff)), [2.5, 97.5]).round(3).tolist()


def report(systems):
    data = validation_inputs()
    cases = cases_for(data)
    if len({family(c["question"]) for c in cases}) != len(cases):
        raise ValueError("Bootstrap expects one question per family")
    phase = json.loads(Path("results/validation/phase_b.json").read_text())
    validate(json.loads(Path("runs/validation-39.json").read_text()), data, phase["adapter"])
    table = {}
    rows = {}
    for name in ["tuned", "base", *systems]:
        values = json.loads(Path(f"runs/validation_{name}.json").read_text())
        for r,c in zip(values, cases, strict=True):
            if r["id"] != c["id"] or r["correct"] != (r["intent"] == c["gold"]) or r["system"] != name:
                raise ValueError("Mismatched rows")
            if r["valid"] and r["verdict"] not in ("pass","fail","critical"):
                raise ValueError("Incomplete grading")
        rows[name] = values
        info = table[name] = summarize(values)
        info["joint"] = sum(map(success, values))
        if name in MODELS:
            a,b = RATES[MODELS[name]]
            info["uncached_price_estimate_usd"] = round((a*info["prompt_tokens"] + b*info["completion_tokens"])/1e6,8)
        if name == "gemini":
            info["estimated_usd"] = info.pop("cost_usd")
        if name != "tuned":
            info["tuned_minus_system"] = paired(values, rows["tuned"])["joint"]
            info["tuned_minus_system"]["bootstrap_95_pp"] = interval(rows["tuned"], values, [c["gold"] for c in cases])
        print(name, info["correct"], info["judge"], info["joint"], info.get("tuned_minus_system"))
    return dict(inputs=phase["inputs"], adapter=phase["adapter"], judge=JUDGE,
                hosted={s:({**MODELS,"gemini":GEMINI})[s] for s in systems if s in MODELS or s=="gemini"},
                systems=table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("systems", nargs="+", choices=SYSTEMS)
    args = parser.parse_args()
    result = report(args.systems)
    Path("results/validation/comparison.json").write_text(json.dumps(result, indent=2)+"\n")
