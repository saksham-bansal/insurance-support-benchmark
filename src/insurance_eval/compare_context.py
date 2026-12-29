"""Pair the two development runs using original CSV row IDs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from scipy.stats import binomtest
from insurance_eval.full_context import inputs
from insurance_eval.classify_context import score,taxonomy
from insurance_eval.run_pilot import MODELS,summarize
from insurance_eval.openrouter_client import connect


def pair(old,new):
    if [x["id"] for x in old] != [x["id"] for x in new]:
        raise ValueError("Mismatched ordering")
    if any(x["verdict"]=="ungraded" for x in old+new):
        raise ValueError("Missing judge verdict")
    wins = sum(a["verdict"]!="pass" and b["verdict"]=="pass" for a,b in zip(old,new))
    losses = sum(a["verdict"]=="pass" and b["verdict"]!="pass" for a,b in zip(old,new))
    return dict(gained=wins,lost=losses,unchanged_pass_status=len(old)-wins-losses,
                exact_p=round(binomtest(wins,wins+losses).pvalue,6) if wins+losses else 1.0)


def read(name):
    return json.loads(Path("runs/"+name+"_100.json").read_text())


def compare():
    catalog,cases = inputs()
    labels = taxonomy(catalog)[1]
    report = {"catalog_sha256":hashlib.sha256(catalog.encode()).hexdigest(),
              "split":"development","judge":"qwen/qwen4-35b-a3b","models":{}}
    for name,model in MODELS.items():
        old,new,classification = read(name),read("full_"+name),read("intent_"+name)
        for group in old,new,classification:
            assert [r["id"] for r in group]==[c["id"] for c in cases]
        assert all(r["truth"]==c["gold"] for r,c in zip(classification,cases))
        report["models"][model]=dict(top_three=summarize(old),full_catalog=summarize(new),
            paired_judge_pass=pair(old,new),intent_only=score(classification,labels),
            full_catalog_clarifications=sum(x["intent"]=="clarify" for x in new),
            full_catalog_off_list=sum(x["intent"] not in labels+["clarify"] for x in new),
            full_catalog_providers=dict(Counter(r["provider"] for r in new)))
    with connect() as db:
        n,amount,pending,held = db.execute("""SELECT count(response),
            sum(json_extract(response,'$.cost')) filter(where response is not null),count(*)-count(response),
            coalesce(sum(charge) filter(where response is null),0) FROM calls""").fetchone()
    report["ledger"]=dict(completed_calls=n,reported_platform_usd=round(amount,8),
                          unconfirmed_count=pending,hold_only_usd=round(held,8))
    report["cost_scope"]="Request-level platform fields exclude provider-side BYOK charges. See docs/full_context.md."
    dst=Path("results/development/context_comparison.json")
    dst.parent.mkdir(exist_ok=True,parents=True)
    dst.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")


if __name__ == "__main__":
    compare()
