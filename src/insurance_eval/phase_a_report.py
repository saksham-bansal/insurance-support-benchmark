"""Validate complete runs and report aggregate metrics without exporting cases."""
import json
from collections import Counter
from pathlib import Path

from insurance_eval.colab_screen import bundle
from insurance_eval.full_context import inputs
from insurance_eval.phase_a import HOSTED
from insurance_eval.run_pilot import JUDGE, summarize


def report():
    prompt,cases = inputs()
    ids = [c["id"] for c in cases]
    out = dict(input_digest=bundle(prompt,cases)[1], judge=JUDGE, systems={})
    for system in [*HOSTED,"liquid_extended"]:
        rows = json.loads(Path(f"runs/phase_a_{system}_100.json").read_text())
        if [r["id"] for r in rows]!=ids or any(r["system"]!=system for r in rows):
            raise ValueError("Unexpected system or case IDs")
        stats = summarize(rows)
        stats.update(model=HOSTED[system.split("_")[0]], max_tokens=2048 if system=="liquid_extended" else 320,
                     providers=Counter(r["provider"] for r in rows),
                     finish=Counter(r["finish"] for r in rows),
                     passed_and_correct=sum(r["correct"] and r["verdict"]=="pass" for r in rows),
                     start_unix=min(r["timestamp"] for r in rows),end_unix=max(r["timestamp"] for r in rows))
        out["systems"][system] = stats
    return out


if __name__=="__main__":
    Path("results/development/phase_a.json").write_text(json.dumps(report(),indent=2)+"\n")
