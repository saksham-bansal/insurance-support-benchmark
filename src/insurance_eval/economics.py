"""Offline scenario calculator. Dollar inputs are assumptions unless sourced from token counts."""
from math import ceil, isfinite
from pathlib import Path
import json
import numpy as np
from insurance_eval.serving import workload
from insurance_eval.phase_b import digest
from insurance_eval.openrouter_client import RATES
from insurance_eval.run_pilot import MODELS

HOURS = 730
VOLUMES = (1000,10000,100000,1000000,10000000)


def gpu_summary(log, data):
    if (log.get("complete") is not True or log["digest"] != digest(data)
            or log["adapter"] != data["adapter"] or log["revision"] != data["revision"]):
        raise ValueError("Incomplete or wrong checkpoint")
    ids = [c["id"] for c in data["cases"]]
    summary = {}
    for arm in ("base","tuned"):
        for batch in (1,4):
            key = f"{arm}_{batch}"
            rows = log["runs"][key]
            if [i for r in rows for i in r["ids"]] != ids:
                raise ValueError("Missing or unpaired inputs")
            for r in rows:
                if not (0 < r["first_s"] <= r["elapsed_s"] and isfinite(r["elapsed_s"])
                        and len(r["ids"]) == len(r["input_tokens"]) == len(r["output_tokens"]) == batch
                        and min(r["output_tokens"]) > 0 and r["peak_gib"] > 0):
                    raise ValueError("Malformed timing")
            seconds = sum(r["elapsed_s"] for r in rows)
            tokens = sum(sum(r["output_tokens"]) for r in rows)
            summary[key] = dict(batches=len(rows), requests=len(ids), seconds=seconds,
                rps=len(ids)/seconds, output_tokens_per_s=tokens/seconds,
                mean_input=sum(sum(r["input_tokens"]) for r in rows)/len(ids),
                mean_output=tokens/len(ids), peak_gib=max(r["peak_gib"] for r in rows),
                truncated=sum(r["truncated"] for r in rows),
                **{f:np.percentile([r[f] for r in rows],[50,95]).tolist() for f in ("first_s","elapsed_s")})
    return dict(gpu=log["gpu"],versions=log["versions"],cuda=log["cuda"],
                load_s=[s["load_s"] for s in log["sessions"]], measurements=summary)


def provision(calls, rps, *, peak=5, utilization=.70, spare=0, hourly=.50, ops=0):
    if calls < 0 or rps <= 0 or not 0 < utilization <= 1 or peak < 1 or min(spare,hourly,ops)<0:
        raise ValueError("Bad capacity assumption")
    count = ceil(calls*peak/(HOURS*3600*utilization*rps)) + spare if calls else 0
    return dict(gpus=count, provisioned_usd=count*hourly*HOURS,
                with_ops_usd=count*hourly*HOURS+ops,
                busy_usd_per_1000=hourly*1000/(3600*rps))


def model():
    read = lambda p: json.loads(Path(p).read_text())
    cpu = read("results/serving/cpu.json")
    systems = read("results/validation/comparison.json")["systems"]
    rates = {s:systems[s]["uncached_price_estimate_usd"]/systems[s]["n"] for s in MODELS}
    a,b = RATES[MODELS["budget"]]
    t = cpu["nano_tokens"]
    rates["template_nano"] = (t["input_tokens"]*a+t["output_tokens"]*b)/1e6/cpu["n"]
    if Path("runs/serving-v1.json").exists():
        gpu = gpu_summary(read("runs/serving-v1.json"), workload())
    else:
        gpu = read("results/serving/t4_summary.json")
    shares = {"local":cpu["destinations"]["budget"]/cpu["n"],
              "tuned_nano":cpu["destinations"]["embedding"]/cpu["n"]}
    result = dict(per_call_usd=rates,gpu=gpu,gpu_share=shares,
        assumptions=dict(hours=HOURS, hourly_usd=.5, calls_per_user=8, peak=5, utilization=.7),
        extra_handoff_break_even_pp_at_one_dollar=100*(rates["budget"]-rates["template_nano"]),
        floor_rps_to_match_nano={s: .5*5*f/(3600*.7*(rates["budget"]-(rates["template_nano"] if s=="tuned_nano" else 0)))
                                 for s,f in shares.items()}, scenarios=[])
    for calls in sorted(set(VOLUMES) | {8*n for n in VOLUMES}):
        costs = {s:round(calls*price,4) for s,price in rates.items()}
        row = dict(calls=calls,api_usd=costs,one_extra_handoff_pct_at_one_dollar=calls*.01)
        if gpu:
            for name,share in shares.items():
                arm = "base" if name=="local" else "tuned"
                row[name] = {}
                for batch in (1,4):
                    speed = gpu["measurements"][f"{arm}_{batch}"]["rps"]
                    scenario = provision(calls*share,speed)
                    scenario["with_api_usd"] = scenario["provisioned_usd"] + (costs["template_nano"] if name=="tuned_nano" else 0)
                    row[name][str(batch)] = scenario
        result["scenarios"].append(row)
    return result


if __name__=="__main__":
    Path("results/serving/economics.json").write_text(json.dumps(model(),indent=2)+"\n")
