"""Recover all completed calls, including individual responses in partial batches."""
from pathlib import Path
import numpy as np
import json
from insurance_eval.full_context import inputs
from insurance_eval.classify_context import taxonomy
from insurance_eval.gemini_benchmark import run_one
from insurance_eval.gemini_client import DB,RATES,connect


def ledger(db):
    db.execute("CREATE TABLE IF NOT EXISTS timeouts (key TEXT PRIMARY KEY)")
    complete,estimated,unknown,reserve,timeouts=db.execute("""
        SELECT count(response),
        coalesce(sum(charge) filter (where response is not null),0),
        count(*)-count(response),
        coalesce(sum(charge) filter (where response is null),0),
        count(*) filter (where response is null and key in (select key from timeouts))
        FROM calls""").fetchone()
    return dict(completed=complete,estimated_usd=round(estimated,9),
                excluded=dict(timed_out=timeouts,other_unconfirmed=unknown-timeouts,
                              budget_hold_only_usd=round(reserve,9)))


def report():
    catalog,cases=inputs()
    stats={"source":"https://ai.google.dev/gemini-api/docs/pricing",
           "rates_as_of":"2026-12-15","currency":"USD","target_per_task":len(cases),
           "basis":"Estimated paid standard prices. No invoice or free-tier credit data.",
           "systems":{}}
    for model,rates in RATES.items():
        for task,prompt in (("full",catalog),("intent",taxonomy(catalog)[0])):
            rows=[]
            for c in cases:
                try:
                    rows.append(run_one(model,task,prompt,c,False))
                except RuntimeError as e:
                    if str(e)!="Gemini cache miss":
                        raise
            if not rows:
                if task=="full" and model!="gemini-2.5-flash-lite":
                    stats["systems"][model]=dict(full=dict(n=0,complete=False,
                        missing_ids=[c["id"] for c in cases],estimated_usd=0))
                continue
            def tokens(key):
                return sum(r["usage"].get(key,0) for r in rows)
            summary=dict(n=len(rows),
                         latency_seconds_p50_p95=np.percentile([r["seconds"] for r in rows],[50,95]).round(3).tolist(),valid=sum(r["valid"] for r in rows),
                         exact_intent_hits=sum(r["correct"] for r in rows),
                         input_tokens=tokens("promptTokenCount"),cached_input_tokens=tokens("cachedContentTokenCount"),
                         generated_tokens=tokens("candidatesTokenCount"),thinking_tokens=tokens("thoughtsTokenCount"),
                         estimated_usd=round(sum(r["estimated_usd"] for r in rows),9),
                         row_ids=[r["id"] for r in rows])
            if task=="full":
                answered={r["id"] for r in rows}
                summary["missing_ids"]=[c["id"] for c in cases if c["id"] not in answered]
                summary["complete"]=len(answered)==len(cases)
            stats["systems"].setdefault(model,dict(input_cached_output_rates_per_million=rates))[task]=summary
            print(model,task,{k:v for k,v in summary.items() if k!="row_ids"})
    with connect(DB) as db:
        stats["ledger"]=ledger(db)
    print(stats["ledger"])
    dest=Path("results/development/gemini_usage.json")
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(stats,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    report()
