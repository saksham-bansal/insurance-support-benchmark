"""Run Gemini independently against the catalog and record exact coverage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import time
from insurance_eval.gemini_client import generate,RATES
from insurance_eval.full_context import inputs
from insurance_eval.classify_context import taxonomy
from insurance_eval.run_pilot import parse,checks


def run_one(model, task, prompt, case, live):
    record=generate(model,prompt,{"question":case["question"]},live,768 if task=="full" else 256)
    fields=["intent","answer"] if task=="full" else ["intent"]
    obj=parse(record,fields)
    row=dict(id=case["id"],correct=obj.get("intent")==case["gold"],valid=bool(obj),
             seconds=record["seconds"],estimated_usd=record["cost"],usage=record["usage"],
             finish=record["finish"],**{k:obj.get(k,"") for k in fields})
    if task=="full":
        row.update(checks(row["answer"],case["reference"]))
    return row


def run(model,task,n,live,workers,start_at=0):
    catalog,cases=inputs()
    prompt=catalog if task=="full" else taxonomy(catalog)[0]
    dest=Path("runs")/f"{model}_{task}_{start_at}_{n}.json"
    def call(case):
        for wait in (0,6):
            time.sleep(wait)
            try:
                return run_one(model,task,prompt,case,live)
            except RuntimeError as exc:
                if "503" not in str(exc) or wait:
                    return str(exc)
            except Exception as exc:
                return type(exc).__name__
    rows=[]
    with ThreadPoolExecutor(workers) as ex:
        for start in range(start_at,n,workers):
            batch=list(ex.map(call,cases[start:min(n,start+workers)]))
            errors=[r for r in batch if isinstance(r,str)]
            rows.extend(r for r in batch if isinstance(r,dict))
            if rows:
                dest.write_text(json.dumps(rows,indent=2))
            print(model,task,len(rows),sum(r["correct"] for r in rows),round(sum(r["estimated_usd"] for r in rows),6),flush=True)
            if errors:
                raise SystemExit(errors[0])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=list(RATES))
    ap.add_argument("--live",action="store_true")
    ap.add_argument("--n",type=int,choices=range(1,101),default=100)
    ap.add_argument("--task",choices=["full","intent"],default="full")
    ap.add_argument("--workers",type=int,choices=range(1,6),default=3)
    ap.add_argument("--start-at",type=int,default=0)
    args=ap.parse_args()
    run(**vars(args))
