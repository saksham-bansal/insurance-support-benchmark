"""Export a 60-response blind review or score a completed offline export."""
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
from sklearn.metrics import cohen_kappa_score


def load(full=False):
    cases = json.loads(Path("data/processed/development.json").read_text())
    systems = {}
    for name in ("template","budget","frontier","product"):
        prefix = "full_" if full and name in ("budget", "frontier") else ""
        results = json.loads(Path(f"runs/{prefix}{name}_100.json").read_text())
        if [r["id"] for r in results] != [c["id"] for c in cases] or len(cases) != 100:
            raise ValueError("Expected the same 100 development IDs for each system")
        systems[name] = results
    return cases, systems


def sample(cases, systems):
    rng = random.Random(117)
    assignments = list(systems)*(60//len(systems))
    rng.shuffle(assignments)
    picked = rng.sample(range(len(cases)),60)
    blind, key = [], []
    for i, name in zip(picked,assignments):
        case, result = cases[i], systems[name][i]
        blind.append(dict(question=case["question"],reference=case["reference"],answer=result["answer"]))
        key.append(result["verdict"])
    digest = hashlib.sha256(json.dumps(blind,sort_keys=True).encode()).hexdigest()[:16]
    return blind, key, digest


def compare(export, key, digest):
    labels = export["labels"]
    if export["set"] != digest or len(labels)!=60 or any(
            x not in ("pass","fail","critical") for x in labels):
        raise ValueError("Use a completed review from this exact sample")
    pairs = [(h,j) for h,j in zip(labels,key) if j!="ungraded"]
    if not pairs:
        raise ValueError("Judge outputs missing")
    human, auto = zip(*pairs)
    kappa = None if len(set(human)) < 2 else float(cohen_kappa_score(human,auto))
    return dict(n=len(pairs), agreement=float(np.mean([h==j for h,j in pairs])),
                kappa=kappa, human_failures=sum(h!="pass" for h in human),
                false_approvals=sum(h!="pass" and j=="pass" for h,j in pairs),
                critical_cases=human.count("critical"),
                critical_misses=sum(h=="critical" and j!="critical" for h,j in pairs))


if __name__ == "__main__":
    full = "--full-context" in sys.argv
    if full:
        sys.argv.remove("--full-context")
    blind, key, digest = sample(*load(full))
    if sys.argv[1:]:
        print(json.dumps(compare(json.loads(Path(sys.argv[1]).read_text()), key, digest),indent=2))
    else:
        page = Path("reports/blind_review.html").read_text()
        page = page.replace("SAMPLE_ID", digest).replace("SAMPLE_ROWS",json.dumps(blind).replace("<","\\u003c"))
        Path("runs/full_context_review.html" if full else "runs/blind_review.html").write_text(page)
