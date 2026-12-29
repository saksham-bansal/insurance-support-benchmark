"""Full-context screen. Cached by default, explicit --live for paid requests."""
import time
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path

from insurance_eval.full_context import inputs
from insurance_eval.openrouter_client import request
from insurance_eval.run_pilot import parse, score, summarize

HOSTED = {"liquid":"liquid/lfm-3-1.7b", "ministral":"mistralai/ministral-3b-2512",
          "gemma":"google/gemma-3-4b-it", "llama":"meta-llama/llama-3.2-3b-instruct"}


def routed(*args):
    for delay in (2, 5, 12, 25, 45, None):
        try:
            return request(*args)
        except RuntimeError as exc:
            if delay is None or "HTTP 429" not in str(exc):
                raise
            time.sleep(delay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live",action="store_true")
    ap.add_argument("--n",type=int,choices=range(1,101),default=100)
    ap.add_argument("--systems",nargs="+",choices=[*HOSTED,"liquid_extended"],default=list(HOSTED))
    args = ap.parse_args()
    prompt, cases = inputs()
    for system in args.systems:
        def run(case):
            try:
                extended = system == "liquid_extended"
                rec = routed(HOSTED["liquid" if extended else system], prompt,
                             {"question":case["question"]}, args.live, 2048 if extended else 320)
                obj = parse(rec, ["intent","answer"])
                return score(case, system, obj.get("intent",""), obj.get("answer",""), rec, args.live)
            except Exception as exc:
                print(system,case["id"],type(exc).__name__,str(exc)[:150],flush=True)
                raise
        with ThreadPoolExecutor(max_workers=2 if system=="llama" else 6) as pool:
            rows = list(pool.map(run,cases[:args.n]))
        Path(f"runs/phase_a_{system}_{args.n}.json").write_text(json.dumps(rows,indent=2))
        print(system,summarize(rows),Counter(r["provider"] for r in rows),flush=True)


if __name__ == "__main__":
    main()
