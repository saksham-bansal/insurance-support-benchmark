"""Grade complete paired validation outputs, verifying provenance before any calls."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
from scipy.stats import binomtest
from insurance_eval.phase_b import build, digest
from insurance_eval.phase_b_validation import validation_inputs
from insurance_eval.run_pilot import JUDGE, parse, score, summarize


def validate(result, data, expected):
    if not re.fullmatch("[a-f0-9]{64}",expected) or result["adapter"]!=expected:
        raise ValueError("Unexpected adapter hash")
    if result["inputs"]!=digest(data):
        raise ValueError("Input digest mismatch")
    ids={str(r["id"]) for r in data["cases"]}
    if len(ids)!=200:
        raise ValueError("Expected 200 validation IDs")
    for arm in ("base","tuned"):
        if set(result[arm])!=ids:
            raise ValueError("Unpaired validation run")
        for r in result[arm].values():
            if set(r)!={"text","finish"} or not isinstance(r["text"],str) or r["finish"] not in ("length","stop"):
                raise ValueError("Malformed record")


def paired(base,tuned):
    if [r["id"] for r in base]!=[r["id"] for r in tuned]:
        raise ValueError("Rows misaligned")
    report={}
    for label,test in {"intent":lambda x:x["correct"],"answer":lambda x:x["verdict"]=="pass",
                       "joint":lambda x:x["correct"] and x["verdict"]=="pass"}.items():
        counts=Counter((test(b),test(t)) for b,t in zip(base,tuned,strict=True))
        wins,losses=counts[False,True],counts[True,False]
        report[label]=dict(both=counts[True,True],neither=counts[False,False],base_only=losses,
             tuned_only=wins,delta_pp=100*(wins-losses)/len(base),
             exact_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.0)
    return report


def reply_reuse(rows, targets):
    """Compare parsed answer strings exactly, independent of predicted intent."""
    answers = [r["answer"] for r in rows if r["valid"]]
    return dict(distinct_answers=len(set(answers)),
                exact_training_replies=sum(a in targets for a in answers))


def grade(path,expected,live):
    data=validation_inputs()
    result=json.loads(path.read_text())
    validate(result,data,expected)
    with open("data/raw/bitext_insurance.csv") as f:
        source=list(csv.DictReader(f))
    cases=[dict(c,gold=source[c["id"]]["intent"],reference=source[c["id"]]["response"]) for c in data["cases"]]
    report=dict(adapter=expected,inputs=result["inputs"],judge=JUDGE)
    train, _ = build()
    targets = {json.loads(s["target"])["answer"] for s in train["examples"]}
    rows={}
    for arm in ("base","tuned"):
        def evaluate(c):
            record=result[arm][str(c["id"])]
            obj=parse(record,["intent","answer"])
            return score(c,arm,obj.get("intent",""),obj.get("answer",""),record,live)
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows[arm]=list(pool.map(evaluate,cases))
        Path(f"runs/validation_{arm}.json").write_text(json.dumps(rows[arm],indent=2))
        if any(r["valid"] and r["verdict"]=="ungraded" for r in rows[arm]):
            raise ValueError("Missing grade on usable response")
        report[arm]=summarize(rows[arm])
        report[arm]["finish"]=Counter(r["finish"] for r in rows[arm])
        report[arm].update(reply_reuse(rows[arm], targets))
        print(arm,report[arm],flush=True)
    report["paired"]=paired(rows["base"],rows["tuned"])
    Path("results/validation/phase_b.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("file",type=Path)
    parser.add_argument("--adapter-sha256",required=True)
    parser.add_argument("--live",action="store_true")
    args=parser.parse_args()
    grade(args.file,args.adapter_sha256,args.live)
