"""Serving scenarios based on the frozen routine mix and observed token counts."""
from insurance_eval.economics import VOLUMES, HOURS, provision
from insurance_eval.openrouter_client import RATES
from insurance_eval.run_pilot import MODELS


def estimate(audit, gpu):
    n = audit["routine_n"]
    routes = audit["destinations"]
    if n != 585 or sum(routes.values()) != n:
        raise ValueError("Routine denominator mismatch")
    share = routes["budget"]/n
    def price(which, model):
        t = audit[which][model]
        a,b = RATES[MODELS[model]]
        return (a*t["input_tokens"] + b*t["output_tokens"])/1e6/n
    plans = [
        ("GPT-5.4",price("full","frontier"),None,0),
        ("GPT-5.4 nano",price("full","budget"),None,0),
        ("Templates + nano",price("fallback","budget"),None,0),
        ("Templates + GPT-5.4",price("fallback","frontier"),None,0),
        ("Templates + original Qwen",0,"base",share),
        ("Templates + tuned Qwen",0,"tuned",share),
        ("Original Qwen alone",0,"base",1),
        ("Tuned Qwen alone",0,"tuned",1),
    ]
    rows = [dict(name=name, api=rate, arm=arm, share=f) for name,rate,arm,f in plans]
    scenarios = []
    for calls in sorted(set(VOLUMES) | {8*v for v in VOLUMES}):
        for batch in (1,4):
            costs = []
            for p in rows:
                speed = gpu["measurements"][f'{p["arm"]}_{batch}']["rps"] if p["arm"] else 1
                count = provision(calls*p["share"],speed)["gpus"]
                costs.append(dict(gpus=count, usd=round(count*.5*HOURS+calls*p["api"],6)))
            scenarios.append(dict(calls=calls,batch=batch,costs=costs))
    return dict(plans=rows, scenarios=scenarios, routine=n, routes=routes)
