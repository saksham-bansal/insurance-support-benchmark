"""Validate the downloaded Colab file before sending any answers for grading."""
from collections import Counter
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from insurance_eval.colab_screen import REVISIONS, bundle
from insurance_eval.full_context import inputs
from insurance_eval.run_pilot import JUDGE, parse, score, summarize


def validate(data, prompt, cases):
    if data["digest"] != bundle(prompt,cases)[1] or set(data["models"])!=set(REVISIONS):
        raise ValueError("Unexpected inputs or model set")
    for size, rows in data["models"].items():
        if set(rows)!={str(c["id"]) for c in cases}:
            raise ValueError("Missing or extra IDs")
        for r in rows.values():
            if (r["model"]!="Qwen/Qwen3.5-"+size or r["revision"]!=REVISIONS[size]
                or r["finish"] not in ("stop","length") or not isinstance(r["text"],str)):
                raise ValueError("Unexpected record")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file",type=Path)
    ap.add_argument("--live",action="store_true")
    args = ap.parse_args()
    prompt,cases = inputs()
    data = json.loads(args.file.read_text())
    validate(data,prompt,cases)
    report = dict(judge=JUDGE, revisions=REVISIONS, max_tokens=320, env=data["env"],digest=data["digest"],models={})
    for size, records in data["models"].items():
        def grade(case):
            r = records[str(case["id"])]
            obj = parse(r,["intent","answer"])
            return score(case,size,obj.get("intent",""),obj.get("answer",""),r,args.live)
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(grade,cases))
        Path(f"runs/phase_a_qwen_{size}.json").write_text(json.dumps(rows,indent=2))
        report["models"][size] = summarize(rows)
        report["models"][size].update(
            finish=Counter(r["finish"] for r in rows),
            passed_and_correct=sum(r["correct"] and r["verdict"]=="pass" for r in rows),
            valid_ungraded=sum(r["valid"] and r["verdict"]=="ungraded" for r in rows))
        print(size, report["models"][size], flush=True)
    Path("results/development/phase_a_qwen.json").write_text(json.dumps(report,indent=2)+"\n")
