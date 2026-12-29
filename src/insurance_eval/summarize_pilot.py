"""Summarize one complete pilot, accounting for reused judge calls only once."""
import json
from pathlib import Path

from insurance_eval.openrouter_client import connect
from insurance_eval.review_answers import load
from insurance_eval.run_pilot import JUDGE, MODELS, summarize

cases, systems = load()
report = dict(split="dev", n=len(cases), models=MODELS, judge=JUDGE,
              retrieval_hits=sum(c["gold"] in c["routes"] for c in cases),
              systems={name:summarize(rows) for name,rows in systems.items()})
with connect() as con:
    report["workspace_ledger"] = {
        model:dict(calls=n, cost_usd=round(total,8), pending_reservations=n-done)
        for model,n,total,done in con.execute(
            "SELECT model,count(*),sum(charge),count(response) FROM calls GROUP BY model")}
report["same_intent_all_four"] = sum(len({r["intent"] for r in row})==1 for row in zip(*systems.values()))
pairs = list(zip(systems["template"],systems["product"]))
assert all(a["intent"] == b["intent"] for a,b in pairs)
report["product_change"] = dict(
    changed=sum(a["answer"]!=b["answer"] for a,b in pairs),
    recovered=sum(a["verdict"]=="fail" and b["verdict"]=="pass" for a,b in pairs),
    lost=sum(a["verdict"]=="pass" and b["verdict"]!="pass" for a,b in pairs))
report["limits"] = ["Provisional single-judge ratings, no human calibration",
                    "Same top-three retriever for both hosted candidates",
                    "Wall times include network and concurrent calls",
                    "Development data only. No production resolution claims."]
dest = Path("results/development/pilot.json")
dest.parent.mkdir(exist_ok=True,parents=True)
dest.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
