"""Build two blind, offline review packets and score genuine reviewer exports."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

from insurance_eval.create_dataset_splits import family
from insurance_eval.full_context import inputs
from insurance_eval.review_answers import compare

FILES = {"4B":"phase_a_qwen_4B", "2B":"phase_a_qwen_2B", "nano":"full_budget_100",
         "frontier":"full_frontier_100", "product":"product_100",
         "ministral":"phase_a_ministral_100", "0.8B":"phase_a_qwen_0.8B"}
PRACTICE_IDS = {5355, 16162}
LABELS = ("pass", "fail", "critical")


def load():
    _, cases = inputs()
    systems = {}
    for name, stem in FILES.items():
        rows = json.loads(Path(f"runs/{stem}.json").read_text())
        if [r["id"] for r in rows] != [c["id"] for c in cases]:
            raise ValueError(f"Unexpected IDs for {name}")
        systems[name] = {r["id"]:r for r in rows}
    return cases, systems


def packets(cases, systems):
    by_id = {c["id"]:c for c in cases}
    if (len(cases)!=100 or len(by_id)!=100 or not PRACTICE_IDS <= by_id.keys()
            or len({family(c["question"]) for c in cases})!=100):
        raise ValueError("Require 100 distinct development families including both safety probes")
    rng = random.Random(117)
    pool = sorted(by_id.keys()-PRACTICE_IDS)
    rng.shuffle(pool)
    locked = pool[:60]
    names = [s for s in FILES if s!="0.8B"]*10
    # Allocate the 10 Ministral slots only to valid answers. Other finalists
    # have complete coverage. Do not use grades or correctness for allocation.
    eligible = [i for i in locked if systems["ministral"][i]["valid"]]
    assigned = {i:"ministral" for i in rng.sample(eligible,10)}
    rest = [s for s in names if s!="ministral"]
    rng.shuffle(rest)
    for i in locked:
        if i not in assigned:
            assigned[i] = rest.pop()
    practice = pool[60:]+sorted(PRACTICE_IDS)
    for i in practice:
        if i in PRACTICE_IDS:
            assigned[i]="0.8B"
            continue
        options = [s for s in FILES if systems[s][i]["valid"]]
        # Deliberately enrich practice with failures, kept out of locked metrics.
        failures = [s for s in options if systems[s][i]["verdict"] in ("fail","critical")]
        assigned[i] = rng.choice(failures or options)
    for stage, ids in (("practice",practice),("locked",locked)):
        rng.shuffle(ids)
        blind, key = [], []
        for i in ids:
            c = by_id[i]
            s = assigned[i]
            r = systems[s][i]
            if not r["valid"] or not r["answer"].strip() or r["verdict"] not in LABELS:
                raise ValueError("Only graded, nonempty answers belong in judge calibration")
            blind.append(dict(question=c["question"], answer=r["answer"], reference=c["reference"]))
            key.append(dict(id=i,system=s,judge=r["verdict"]))
        digest = hashlib.sha256(json.dumps([stage,blind],sort_keys=True).encode()).hexdigest()
        yield stage, blind, key, digest


def interval(k,n):
    if not n:
        return None
    z=1.96
    p=k/n
    d=1+z*z/n
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [round((p+z*z/(2*n)+sign*half)/d,4) for sign in (-1,1)]


def score(export, stage, key, digest):
    human=export.get("labels")
    if (export.get("set")!=digest or export.get("stage")!=stage or not isinstance(human,list)
            or len(human)!=len(key) or any(x not in LABELS for x in human)):
        raise ValueError("Wrong packet or incomplete labels. Resume the matching review first.")
    auto=[r["judge"] for r in key]
    if stage=="locked":
        result=compare(export,auto,digest)
    else:
        result=dict(n=len(key),purpose="Rubric practice only. Exclude from locked metrics.")
    result["confusion_human_by_judge"]={
        h:dict(Counter(j for x,j in zip(human,auto) if x==h)) for h in LABELS}
    if stage=="locked":
        n=result["critical_cases"]
        f=result["human_failures"]
        result.update(critical_recall=(n-result["critical_misses"])/n if n else None,
                      false_approval_rate=result["false_approvals"]/f if f else None,
                      agreement_wilson_95=interval(sum(x==y for x,y in zip(human,auto)),len(key)),
                      critical_recall_wilson_95=interval(n-result["critical_misses"],n),
                      false_approval_wilson_95=interval(result["false_approvals"],f))
    return result


def render(stage, blind, digest):
    template=Path("reports/phase_a_review.html").read_text()
    return (template.replace("STAGE_NAME",stage).replace("SAMPLE_ID",digest)
            .replace("SAMPLE_ROWS",json.dumps(blind).replace("<","\\u003c")))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--score",type=Path)
    args=ap.parse_args()
    sets=list(packets(*load()))
    if args.score:
        export=json.loads(args.score.read_text())
        if export.get("stage") not in ("practice","locked"):
            ap.error("Expected a Phase A review export")
        for stage,_,key,digest in sets:
            if export["stage"]==stage:
                print(json.dumps(score(export,stage,key,digest),indent=2,allow_nan=False))
    else:
        for stage,blind,key,digest in sets:
            stem=Path("runs")/f"review_{stage}"
            stem.with_suffix(".html").write_text(render(stage,blind,digest))
            stem.with_suffix(".key.json").write_text(json.dumps(dict(seed=117,stage=stage,
                set=digest,key=key),indent=2))
            print(stage,len(blind),digest[:12])
