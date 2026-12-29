"""Run the same dev IDs using a fixed catalog. No classifier or embedding needed."""
import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from insurance_eval.run_pilot import evaluate, summarize, MODELS


def inputs():
    prompt = Path("prompts/insurance_workflows.txt").read_text()
    with open("data/raw/bitext_insurance.csv") as f:
        rows = list(csv.DictReader(f))
    split = json.loads(Path("data/processed/row_splits.json").read_text())
    training = [r for r,s in zip(rows,split,strict=True) if s=="train"]
    keys = re.findall(r"^([a-z_]+):", prompt,re.M)
    if len(keys)!=39 or set(keys)!={r["intent"] for r in training}:
        raise ValueError("Catalog must include exactly the 39 training intents")
    def slots(t):
        return set(re.findall(r"\{\{([A-Z_]+)\}\}", t))
    if slots(prompt)-slots(" ".join(r["response"] for r in training)):
        raise ValueError("Unknown placeholder")
    ids = np.flatnonzero(np.array(split)=="dev")
    np.random.default_rng(117).shuffle(ids)
    assert len(ids)==100
    return prompt,[dict(id=int(i),question=rows[i]["instruction"],gold=rows[i]["intent"],
                        reference=rows[i]["response"]) for i in ids]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n",type=int,choices=range(1,101),default=2)
    ap.add_argument("--live",action="store_true")
    ap.add_argument("--systems",nargs="+",choices=list(MODELS),default=list(MODELS))
    args = ap.parse_args()
    prompt,cases = inputs()
    for system in args.systems:
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(lambda c:evaluate(c,system,args.live,True,catalog=prompt),cases[:args.n]))
        Path(f"runs/full_{system}_{args.n}.json").write_text(json.dumps(rows,indent=2))
        print(system,summarize(rows),flush=True)
