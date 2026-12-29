"""Paced single-model recovery. Stop on daily quota, budget or persistent outage."""
import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import httpx
from insurance_eval.full_context import inputs
from insurance_eval.gemini_benchmark import run_one
from insurance_eval.classify_context import taxonomy
from insurance_eval.gemini_client import RATES


def run(model,task,interval,validation=False):
    if validation:
        from insurance_eval.compare_validation import cases_for, validation_inputs
        data = validation_inputs()
        cat, cases = data["prompt"], cases_for(data)
    else:
        cat,cases=inputs()
    prompt=cat if task=="full" else taxonomy(cat)[0]
    stop=threading.Event()
    lock=threading.Lock()
    next_at=0
    failures=0

    def send(case):
        nonlocal next_at, failures
        try:
            run_one(model,task,prompt,case,False)
            return
        except RuntimeError as e:
            if str(e)!="Gemini cache miss":
                raise
        for attempt in range(2):
            with lock:
                if stop.wait(max(0,next_at-time.monotonic())):
                    return
                next_at=time.monotonic()+interval
            try:
                run_one(model,task,prompt,case,True)
                failures=0
                print("completed",case["id"],flush=True)
                return
            except (RuntimeError,httpx.HTTPError) as e:
                msg=str(e) if isinstance(e,RuntimeError) else type(e).__name__
                print(case["id"],msg,flush=True)
                if "Unconfirmed" in msg:
                    return
                if "PerMinute" in msg and "PerDay" not in msg and not attempt:
                    with lock:
                        next_at=time.monotonic()+62
                    continue
                failures+=1
                if failures>=3 or not any(k in msg for k in ("503","Timeout","ConnectError")):
                    stop.set()
                return
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(send,cases))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=list(RATES))
    ap.add_argument("--task",choices=["full","intent"],default="full")
    ap.add_argument("--interval",type=float,default=4.3)
    ap.add_argument("--live",action="store_true",required=True)
    ap.add_argument("--validation", action="store_true")
    args=ap.parse_args()
    run(args.model,args.task,args.interval,args.validation)
