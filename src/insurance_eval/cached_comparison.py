"""Offline-only matched analysis for interrupted or complete catalog runs."""
import json
from pathlib import Path

from insurance_eval.compare_context import pair,read
from insurance_eval.full_context import inputs
from insurance_eval.classify_context import classify,score,taxonomy
from insurance_eval.run_pilot import evaluate,MODELS,summarize


def cached(fn,*args):
    try:
        return fn(*args)
    except RuntimeError as err:
        if not str(err).startswith("Missing cached response"):
            raise
        return None


def report():
    catalog,cases = inputs()
    prompt,labels = taxonomy(catalog)
    out = {"split":"dev","target_n":len(cases),"models":{}}
    for system,model in MODELS.items():
        old = {r["id"]:r for r in read(system)}
        joint, intent = [], []
        for case in cases:
            result = cached(evaluate,case,system,False,True,catalog)
            if result is not None and result["verdict"]!="ungraded":
                joint.append(result)
            pred = cached(classify,case,model,prompt,labels,False)
            if pred is not None:
                intent.append(pred)
        ids = [r["id"] for r in joint]
        matched = [old[i] for i in ids]
        item = dict(paired_n=len(ids), paired_ids=ids,
                    classification_only_hits=sum(x["prediction"]==x["truth"] for x in intent),
                    classification_only_n=len(intent))
        if joint:
            item.update(full=summarize(joint),top3=summarize(matched),judge_changes=pair(matched,joint))
        if len(intent)==len(cases):
            item["classification_only"]=score(intent,labels)
        out["models"][model]=item
    dest=Path("results/development/cached_comparison.json")
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    return out


if __name__=="__main__":
    for model,result in report()["models"].items():
        print(model,{k:v for k,v in result.items() if k!="paired_ids"})
